"""Prepare separate RTX-derived lock profiles using only public PyPI metadata.

Never install packages, resolve floating versions, or modify the source RTX lock.
Only the explicitly requested package may differ from the trusted base inventory.
"""

import argparse
import copy
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROFILES = {"team-gliclass": ("gliclass", "0.1.22"),
            "team-nandi": ("transformers", "5.4.0")}


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def fetch_metadata(name, version):
    if not re.fullmatch(r"[a-z0-9-]+", name) or not re.fullmatch(r"[0-9A-Za-z.!+_-]+", version):
        raise ValueError("Invalid public package identity")
    url = f"https://pypi.org/pypi/{name}/{version}/json"
    with urllib.request.urlopen(url, timeout=30) as response:
        if urlsplit(response.geturl()).hostname != "pypi.org":
            raise ValueError("Unexpected metadata host")
        return json.load(response)


def build(base, profile, fetch=fetch_metadata):
    """A conflict returns no installable lock; no dependency is silently updated."""
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    name, version = PROFILES[profile]
    packages = {canonical(p["name"]): copy.deepcopy(p) for p in base["packages"]}
    if len(packages) != len(base["packages"]) or "torch" not in packages:
        raise ValueError("Invalid base inventory")
    metadata = fetch(name, version)
    info = metadata["info"]
    if canonical(info["name"]) != name or info["version"] != version:
        raise ValueError("Unexpected package metadata")
    filename = f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
    wheels = [w for w in metadata["urls"] if w["filename"] == filename and not w.get("yanked")]
    if len(wheels) != 1:
        return {"status": "not_ready", "diagnostic_code": "public_wheel_unavailable"}
    wheel = wheels[0]
    url, checksum = urlsplit(wheel["url"]), wheel["digests"]["sha256"]
    if (url.scheme != "https" or url.hostname != "files.pythonhosted.org"
            or url.username or url.password or url.query or url.fragment
            or url.path.rsplit("/", 1)[-1] != filename
            or not re.fullmatch(r"[a-f0-9]{64}", checksum)):
        raise ValueError("Unexpected public wheel")
    if name == "gliclass" and name in packages and packages[name]["version"] != version:
        return {"status": "not_ready", "diagnostic_code": "base_package_conflict"}
    packages[name] = {"name": name, "version": version, "url": wheel["url"], "sha256": checksum}
    target = dict(base["source_environment"])
    target["extra"] = ""
    python = target["python_full_version"]
    metadata_by_name = {name: metadata}
    # Check reverse requirements as well: replacing Transformers can break an unchanged SDK.
    # Non-PyPI base wheels remain trusted as base artifacts, not newly resolved wheels.
    for key, package in sorted(packages.items()):
        if key not in metadata_by_name:
            metadata_by_name[key] = fetch(key, str(Version(package["version"]).public))
    issues = []
    extras = {key: {""} for key in packages}
    checked = set()
    while True:
        pending = {(key, extra) for key in packages for extra in extras[key]} - checked
        if not pending:
            break
        for key, extra in sorted(pending):
            checked.add((key, extra))
            info = metadata_by_name[key]["info"]
            if (canonical(info["name"]) != key
                    or Version(info["version"]).public != Version(packages[key]["version"]).public):
                raise ValueError("Unexpected dependency metadata")
            if (info.get("requires_python")
                    and not SpecifierSet(info["requires_python"]).contains(python)):
                issues.append({"package": key, "diagnostic_code": "python_conflict"})
            for declared in info.get("requires_dist") or []:
                req = Requirement(declared)
                if req.marker and not req.marker.evaluate({**target, "extra": extra}):
                    continue
                dependency = canonical(req.name)
                if req.url:
                    issues.append({"package": key, "dependency": dependency,
                                   "diagnostic_code": "non_public_requirement"})
                elif dependency not in packages:
                    issues.append({"package": key, "dependency": dependency,
                                   "diagnostic_code": "missing_base_dependency"})
                elif not req.specifier.contains(packages[dependency]["version"], prereleases=True):
                    issues.append({"package": key, "dependency": dependency,
                                   "diagnostic_code": "base_version_conflict"})
                else:
                    extras[dependency].update(req.extras)
    if issues:
        unique = {json.dumps(i, sort_keys=True): i for i in issues}
        return {"status": "not_ready", "diagnostic_code": "dependency_conflict",
                "issues": [unique[key] for key in sorted(unique)]}
    lock = copy.deepcopy(base)
    lock.update(profile=profile, run=profile + "-derived", packages=sorted(packages.values(),
                key=lambda p: p["name"]), package_count=len(packages), source_smoke_passed=False,
                lock_redeployment_verified=False, gpu_performance_verified=False,
                quality_evaluated=False, dependency_validation="public_pypi_metadata_only",
                modification=f"Only {name}=={version} selected; other RTX artifacts unchanged")
    return {"status": "prepared", "gpu_checked": False, "lock": lock}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "env/team_rtx.lock.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        from followup.team_lock import requirements

        base_bytes = args.base.read_bytes()
        base = json.loads(base_bytes)
        if args.output.is_symlink():
            raise ValueError("Output cannot be a symlink")
        args.output.mkdir(parents=True, exist_ok=False)
        cache = {}

        def fetch(name, version):
            key = (name, version)
            if key not in cache:
                cache[key] = fetch_metadata(name, version)
            return cache[key]

        results = {}
        for profile in PROFILES:
            try:
                result = build(base, profile, fetch)
                lock = result.pop("lock", None)
                if lock is not None:
                    lock["base_lock_sha256"] = hashlib.sha256(base_bytes).hexdigest()
                    stem = profile.replace("-", "_") + ".lock"
                    with (args.output / (stem + ".json")).open("x") as stream:
                        json.dump(lock, stream, indent=2)
                        stream.write("\n")
                    text = requirements(lock).replace(
                        "# Original smoke passed; redeployment from this lock "
                        "has NOT been verified.",
                        "# Prepared profile; installation and GPU compatibility NOT verified.")
                    with (args.output / (stem + ".txt")).open("x") as stream:
                        stream.write(text)
                results[profile] = result
            except Exception:
                results[profile] = {"status": "not_ready",
                                    "diagnostic_code": "public_metadata_or_output_unavailable"}
        with (args.output / "status.json").open("x") as stream:
            json.dump(results, stream, indent=2)
        print(json.dumps(results))
        return 0 if all(r["status"] == "prepared" for r in results.values()) else 1
    except Exception:
        print(json.dumps({"status": "not_ready", "diagnostic_code": "lock_builder_setup_failed"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
