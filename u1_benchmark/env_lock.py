"""Audited wheel-only environments. Resolution never installs into the host."""
import email
import hashlib
import json
import platform
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename

from .core import ROOT, digest, read, sha, write

PROFILES = {"team-t4": "team_environment", "team-t4-laya": "team_rtx",
            "team-rtx": "team_rtx", "team-d3": "team_d3",
            "team-gliclass": "team_gliclass", "team-nandi": "team_nandi"}
HOSTS = {"files.pythonhosted.org", "pypi.nvidia.com", "download.pytorch.org",
         "download-r2.pytorch.org"}
TARGET = {"implementation_name": "cpython", "implementation_version": "3.13.0",
          "os_name": "posix", "platform_machine": "x86_64", "platform_system": "Linux",
          "platform_release": "", "platform_version": "", "python_full_version": "3.13.0",
          "platform_python_implementation": "CPython", "python_version": "3.13",
          "sys_platform": "linux"}
PLATFORMS = [f"manylinux_2_{v}_x86_64" for v in range(28, 4, -1)] + [
    "manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
CANONICAL_LOCK = ROOT / "env/team_rtx.lock.json"


def target_host():
    return (sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 13)
            and platform.system() == "Linux" and platform.machine() == "x86_64")


def immutable(name):
    return name in {"torch", "torchvision", "torchaudio", "triton"} or name.startswith(("nvidia-", "cuda-"))


def inventory(packages):
    result = {}
    for row in packages:
        name = canonicalize_name(row["name"])
        if name in result or name != row["name"]:
            raise ValueError("Duplicate or noncanonical package: " + name)
        result[name] = row
    if not result:
        raise ValueError("Empty package inventory")
    return result


def protected_stack(packages):
    return {name: {key: row[key] for key in ("version", "url", "sha256")}
            for name, row in inventory(packages).items() if immutable(name)}


def verify_protected(packages):
    expected = protected_stack(read(CANONICAL_LOCK)["packages"])
    if protected_stack(packages) != expected:
        raise ValueError("Immutable stack differs from canonical team_rtx lock")
    return expected


def artifact(row):
    parsed = urlsplit(row["url"])
    if (re.search(r"[\s\x00-\x1f\x7f]", row["url"])
            or parsed.scheme != "https" or parsed.hostname not in HOSTS or parsed.username
            or parsed.password or parsed.query or parsed.fragment or parsed.port not in (None, 443)
            or not re.fullmatch(r"[a-f0-9]{64}", row.get("sha256", ""))):
        raise ValueError("Unverified wheel artifact")
    name, version, _, tags = parse_wheel_filename(unquote(parsed.path.rsplit("/", 1)[-1]))
    allowed = set(cpython_tags((3, 13), abis=["cp313"], platforms=PLATFORMS))
    allowed.update(compatible_tags((3, 13), interpreter="cp313", platforms=PLATFORMS))
    if name != row["name"] or str(version) != row["version"] or not tags & allowed:
        raise ValueError("Wheel identity or CP313 Linux tags disagree")


def closure(packages, roots):
    """Check every reverse dependency, recursively activating requested extras."""
    rows = inventory(packages)
    pending = list(roots)
    visited = set()
    while pending:
        req = Requirement(pending.pop())
        if req.url:
            raise ValueError("Direct dependency URLs are not permitted")
        if req.marker and not req.marker.evaluate({**TARGET, "extra": ""}):
            continue
        name = canonicalize_name(req.name)
        row = rows.get(name)
        if row is None or not req.specifier.contains(row["version"], prereleases=True):
            raise ValueError("Target dependency unsatisfied: " + str(req))
        provided = {canonicalize_name(e) for e in row.get("provides_extra", [])}
        if not {canonicalize_name(e) for e in req.extras} <= provided:
            raise ValueError("Unknown dependency extra: " + str(req))
        for extra in {"", *req.extras}:
            if (name, extra) in visited:
                continue
            visited.add((name, extra))
            for text in row.get("requires_dist", []):
                child = Requirement(text)
                if child.marker is None or child.marker.evaluate({**TARGET, "extra": extra}):
                    child.marker = None
                    pending.append(str(child))
    if {name for name, _ in visited} != set(rows):
        raise ValueError("Packages outside requested dependency closure")


def validate_lock(lock):
    if (lock.get("format_version") != 2 or lock.get("status") != "resolved"
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", lock.get("run", ""))
            or lock.get("profile") not in {*PROFILES, "custom"}
            or lock.get("target_environment") != TARGET
            or lock.get("target_marker_closure_verified") is not True
            or lock.get("wheel_metadata_verified") is not True):
        raise ValueError("Expected audited resolved v2 environment lock")
    rows = inventory(lock["packages"])
    if len(rows) != lock.get("package_count"):
        raise ValueError("Package count mismatch")
    for row in rows.values():
        artifact(row)
        if not SpecifierSet(row.get("requires_python", "")).contains("3.13.0"):
            raise ValueError("Python 3.13 incompatible")
        if not re.fullmatch(r"[a-f0-9]{64}", row.get("metadata_sha256", "")):
            raise ValueError("Missing wheel METADATA hash")
    protected = verify_protected(lock["packages"])
    if (protected != lock.get("immutable_stack")
            or lock.get("immutable_stack_lock_sha256") != sha(CANONICAL_LOCK)):
        raise ValueError("Immutable stack mismatch")
    closure(lock["packages"], lock["root_requirements"])
    return lock


def load_spec(spec):
    path = Path(spec).resolve() if isinstance(spec, (str, Path)) else None
    value = read(path) if path else dict(spec)
    if set(value) - {"profile", "base_lock", "packages", "allow_changes"}:
        raise ValueError("Unknown environment spec fields")
    selected = value.get("profile", "custom")
    if selected != "custom" and selected not in PROFILES:
        raise ValueError("Unknown environment profile")
    if "base_lock" in value:
        base_path = Path(value["base_lock"])
        if not base_path.is_absolute():
            base_path = (path.parent if path else ROOT) / base_path
    elif selected in PROFILES:
        base_path = ROOT / "env" / (PROFILES[selected] + ".lock.json")
    else:
        raise ValueError("Custom environment requires base_lock")
    base = read(base_path)
    old = inventory(base["packages"])
    verify_protected(base["packages"])
    for row in old.values():
        artifact(row)
    changes = value.get("packages", {})
    allowed = value.get("allow_changes", [])
    if not isinstance(changes, dict) or not isinstance(allowed, list):
        raise ValueError("packages must be a mapping; allow_changes must be a list")
    if any(not isinstance(n, str) or canonicalize_name(n) != n or immutable(n) for n in allowed):
        raise ValueError("Invalid or immutable permitted package")
    if any(n not in allowed for n in changes):
        raise ValueError("Every package override must be explicitly permitted")
    roots = []
    for name in sorted(set(old) | set(changes)):
        text = changes.get(name, name + "==" + old[name]["version"] if name in old else "")
        req = Requirement(text)
        if canonicalize_name(req.name) != name or req.marker or req.url:
            raise ValueError("Invalid package override")
        roots.append(str(req))
    return value, base_path, base, roots


def resolver_requirements(base, roots, changes):
    """Keep original artifact URLs, including NVIDIA wheels unavailable on PyPI."""
    rows = inventory(base["packages"])
    result = []
    for text in roots:
        req = Requirement(text)
        name = canonicalize_name(req.name)
        if name in rows and (immutable(name) or name not in changes):
            row = rows[name]
            artifact(row)
            result.append(f"{name} @ {row['url']}#sha256={row['sha256']}")
        else:
            result.append(text)
    return result


def _download_metadata(row, folder):
    artifact(row)
    filename = folder / (row["name"] + ".whl")
    with urlopen(row["url"], timeout=120) as response, filename.open("xb") as stream:
        if urlsplit(response.url).hostname not in HOSTS:
            raise ValueError("Unexpected wheel redirect")
        while block := response.read(1024 * 1024):
            stream.write(block)
    if sha(filename) != row["sha256"]:
        raise ValueError("Wheel hash mismatch")
    with zipfile.ZipFile(filename) as wheel:
        names = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
        if len(names) != 1:
            raise ValueError("Ambiguous wheel METADATA")
        raw = wheel.read(names[0])
    meta = email.message_from_bytes(raw)
    if canonicalize_name(meta["Name"]) != row["name"] or meta["Version"] != row["version"]:
        raise ValueError("Wheel METADATA identity mismatch")
    row.update(metadata_sha256=hashlib.sha256(raw).hexdigest(),
               requires_python=meta.get("Requires-Python", ""),
               requires_dist=meta.get_all("Requires-Dist", []),
               provides_extra=meta.get_all("Provides-Extra", []))


def verified_metadata(path, base):
    """Reuse only pip metadata bound to the original installed RTX wheel bytes."""
    expected = read(CANONICAL_LOCK)["source_install_report_sha256"]
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected or base.get("source_install_report_sha256") != expected:
        raise ValueError("Unrecognized base report")
    rows, cached = inventory(base["packages"]), {}
    for item in json.loads(raw)["install"]:
        meta, info = item["metadata"], item["download_info"]
        name = canonicalize_name(meta["name"])
        prior = rows.get(name)
        if prior and (meta["version"], info["url"], info["archive_info"]["hashes"]["sha256"]) == (
                prior["version"], prior["url"], prior["sha256"]):
            cached[name] = dict(prior, metadata_sha256=digest(meta), metadata_source="installed_pip_report",
                                requires_python=meta.get("requires_python", ""),
                                requires_dist=meta.get("requires_dist", []),
                                provides_extra=meta.get("provides_extra", []))
    return cached


def resolve(spec, output, *, base_report=None):
    """Create a new output directory containing status.json and, on success, lock.json."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = {"status": "not_ready", "gpu_checked": False, "weights_downloaded": False,
             "lock_redeployment_verified": False}
    try:
        value, base_path, base, roots = load_spec(spec)
        state["profile"] = value.get("profile", "custom")
        if not target_host():
            state["diagnostic_code"] = "requires_linux_x86_64_cpython313"
            return state
        with tempfile.TemporaryDirectory(prefix="wheels-", dir=output) as scratch:
            scratch = Path(scratch)
            requirements = scratch / "requirements.txt"
            changes = value.get("packages", {})
            cached = {}
            constraint_args = []
            if base_report:
                cached = verified_metadata(base_report, base)
                # Resolve the changed dependency graph against the frozen remainder.
                # validate_lock checks all reverse edges on the merged inventory.
                if not changes:
                    raise ValueError("An incremental resolution requires requested packages")
                selected = [r for r in roots if canonicalize_name(Requirement(r).name) in changes]
                constraints = scratch / "constraints.txt"
                constraints.write_text("\n".join(r for r in roots if r not in selected) + "\n")
                constraint_args = ["-c", str(constraints)]
            else:
                selected = resolver_requirements(base, roots, changes)
            requirements.write_text("\n".join(selected) + "\n")
            report_path = output / "resolve.json"
            command = [sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check",
                       "install", "--dry-run", "--ignore-installed", "--no-cache-dir",
                       "--only-binary=:all:", "--index-url", "https://pypi.org/simple",
                       "--extra-index-url", "https://download.pytorch.org/whl/cu130",
                       "--extra-index-url", "https://pypi.nvidia.com", "--report", str(report_path),
                       *constraint_args, "-r", str(requirements)]
            with (output / "resolve.log").open("x") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
            packages = []
            old = inventory(base["packages"])
            for item in read(report_path)["install"]:
                if item.get("is_yanked"):
                    raise ValueError("Yanked wheel")
                info = item["download_info"]
                row = {"name": canonicalize_name(item["metadata"]["name"]),
                       "version": item["metadata"]["version"], "url": info["url"],
                       "sha256": info["archive_info"]["hashes"]["sha256"]}
                if base_report and row["name"] in old and row["name"] not in changes:
                    if row["version"] != old[row["name"]]["version"]:
                        raise ValueError("Resolver changed a frozen package")
                    continue
                _download_metadata(row, scratch)
                packages.append(row)
            if base_report:
                for name, prior in old.items():
                    if name in changes:
                        continue
                    row = cached.get(name)
                    if row is None:
                        row = dict(prior)
                        _download_metadata(row, scratch)
                    packages.append(row)
            new = inventory(packages)
            allowed = set(value.get("allow_changes", []))
            for name in old.keys() | new.keys():
                if name in allowed and not immutable(name):
                    continue
                if name not in old or name not in new or any(
                        old[name][k] != new[name][k] for k in ("version", "url", "sha256")):
                    raise ValueError("Unpermitted package change: " + name)
            lock = {"format_version": 2, "status": "resolved", "profile": state["profile"],
                    "run": "explicit-wheel-resolution", "packages": sorted(packages, key=lambda r: r["name"]),
                    "package_count": len(packages), "root_requirements": roots,
                    "target_environment": TARGET, "base_lock_sha256": sha(base_path),
                    "spec_sha256": digest(value), "target_marker_closure_verified": True,
                    "immutable_stack_lock_sha256": sha(CANONICAL_LOCK),
                    "wheel_metadata_verified": True, "lock_redeployment_verified": False,
                    "gpu_performance_verified": False, "quality_evaluated": False,
                    "immutable_stack": {n: {k: p[k] for k in ("version", "url", "sha256")}
                                        for n, p in new.items() if immutable(n)}}
            if base_report:
                lock["source_install_report_sha256"] = base["source_install_report_sha256"]
            validate_lock(lock)
            write(output / "lock.json", lock)
            state.update(status="resolved", lock_path=str(output / "lock.json"),
                         lock_sha256=sha(output / "lock.json"), package_count=len(packages))
    except Exception as error:
        state.update(diagnostic_code="resolution_failed", error_type=type(error).__name__)
    finally:
        write(output / "status.json", state)
    return state
