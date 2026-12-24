"""Audited wheel-only environments. Resolution never installs into the host."""
import email
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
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
DELTA_RUN = "profile-wheel-delta"


def target_host():
    return (sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 13)
            and platform.system() == "Linux" and platform.machine() == "x86_64")


def immutable(name):
    return name in {"torch", "torchvision", "torchaudio", "triton"} or name.startswith(
        ("nvidia-", "cuda-")
    )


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


@lru_cache(maxsize=1)
def _target_tags():
    allowed = set(cpython_tags((3, 13), abis=["cp313"], platforms=PLATFORMS))
    allowed.update(compatible_tags((3, 13), interpreter="cp313", platforms=PLATFORMS))
    return allowed


def artifact(row):
    parsed = urlsplit(row["url"])
    if (re.search(r"[\s\x00-\x1f\x7f]", row["url"])
            or parsed.scheme != "https" or parsed.hostname not in HOSTS or parsed.username
            or parsed.password or parsed.query or parsed.fragment or parsed.port not in (None, 443)
            or not re.fullmatch(r"[a-f0-9]{64}", row.get("sha256", ""))):
        raise ValueError("Unverified wheel artifact")
    name, version, _, tags = parse_wheel_filename(unquote(parsed.path.rsplit("/", 1)[-1]))
    if name != row["name"] or str(version) != row["version"] or not tags & _target_tags():
        raise ValueError("Wheel identity or CP313 Linux tags disagree")


def _dependencies(row, extras):
    for text in row.get("requires_dist", []):
        child = Requirement(text)
        if child.marker is None or any(
            child.marker.evaluate({**TARGET, "extra": extra}) for extra in extras
        ):
            if child.url:
                raise ValueError("Direct dependency URLs are not permitted")
            child.marker = None
            yield child


def _reachable(rows, roots):
    """Check every reverse dependency, recursively activating requested extras."""
    pending = list(map(Requirement, roots))
    visited = set()
    while pending:
        req = pending.pop()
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
            pending.extend(_dependencies(row, [extra]))
    return {name for name, _ in visited}


def closure(packages, roots):
    rows = inventory(packages)
    if _reachable(rows, roots) != set(rows):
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
    if lock["run"] == DELTA_RUN:
        _validate_delta(lock, rows)
        closure(lock["packages"], lock["root_requirements"])
        return lock
    protected = verify_protected(lock["packages"])
    if (protected != lock.get("immutable_stack")
            or lock.get("immutable_stack_lock_sha256") != sha(CANONICAL_LOCK)):
        raise ValueError("Immutable stack mismatch")
    closure(lock["packages"], lock["root_requirements"])
    return lock


def _profile_path(profile):
    if profile not in ("team-rtx", "team-d3", "team-gliclass", "team-nandi"):
        raise ValueError("Expected a built-in base profile")
    return ROOT / "env" / (PROFILES[profile] + ".lock.json")


def _delta_requests(packages):
    if not isinstance(packages, dict) or not packages:
        raise ValueError("Expected package names and version constraints")
    requests = {}
    for key, value in packages.items():
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9]+([-_.]+[A-Za-z0-9]+)*", key):
            raise ValueError("Invalid package name")
        name = canonicalize_name(key)
        if immutable(name) or name in requests:
            raise ValueError("Immutable or duplicate package: " + name)
        if (not isinstance(value, str) or not re.fullmatch(r"[0-9a-zA-Z.!*+<>=~,_ -]+", value)
                or "===" in value):
            raise ValueError("Expected only version constraints for " + name)
        try:
            spec = SpecifierSet(value)
        except ValueError:
            raise ValueError("Invalid version constraints for " + name) from None
        if not spec:
            raise ValueError("Missing version constraint for " + name)
        requests[name] = name + str(spec)
    return requests


def _same_artifact(left, right):
    return all(left[k] == right[k] for k in ("version", "url", "sha256"))


def _delta_roots(base, requests):
    return [requests.get(name, name) for name in sorted(base.keys() | requests.keys())]


def _check_delta_metadata(row):
    if (not isinstance(row.get("requires_python"), str)
            or not isinstance(row.get("requires_dist"), list)
            or not isinstance(row.get("provides_extra"), list)):
        raise ValueError("Incomplete wheel metadata: " + row["name"])
    for text in row["requires_dist"]:
        req = Requirement(text)
        if req.url:
            raise ValueError("Direct dependency URLs are not permitted")
        if any(spec.operator == "===" for spec in req.specifier):
            raise ValueError("Arbitrary dependency versions are not permitted")


def _validate_delta(lock, rows):
    # Never follow a path or trust a stack supplied by the lock itself.
    path = _profile_path(lock["profile"])
    expected = sha(path)
    if (lock.get("base_lock_sha256") != expected
            or lock.get("immutable_stack_lock_sha256") != expected):
        raise ValueError("Delta base differs from the selected built-in profile")
    base = read(path)["packages"]
    stack = protected_stack(base)
    if stack != protected_stack(lock["packages"]) or stack != lock.get("immutable_stack"):
        raise ValueError("Immutable stack differs from the selected built-in profile")
    requests = _delta_requests(lock.get("delta"))
    old = inventory(base)
    if (lock.get("spec_sha256") != digest({"profile": lock["profile"], "packages": lock["delta"]})
            or lock.get("root_requirements") != _delta_roots(old, requests)
            or not old.keys() <= rows.keys()):
        raise ValueError("Inconsistent profile delta or missing base package")
    for row in rows.values():
        _check_delta_metadata(row)
    related = _reachable(rows, requests.values())
    for name, row in rows.items():
        if name in old and _same_artifact(row, old[name]):
            continue
        if name not in related or (name in old and row["version"] == old[name]["version"]):
            raise ValueError("Unpermitted package change: " + name)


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
        final = urlsplit(response.url)
        if final.scheme != "https" or final.hostname not in HOSTS or final.port not in (None, 443):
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
    if (meta.defects or len(meta.get_all("Name", [])) != 1
            or len(meta.get_all("Version", [])) != 1
            or len(meta.get_all("Requires-Python", [])) > 1
            or canonicalize_name(meta["Name"]) != row["name"] or meta["Version"] != row["version"]):
        raise ValueError("Wheel METADATA identity mismatch")
    row.update(metadata_sha256=hashlib.sha256(raw).hexdigest(),
               requires_python=meta.get("Requires-Python", ""),
               requires_dist=meta.get_all("Requires-Dist", []),
               provides_extra=meta.get_all("Provides-Extra", []))


def verified_metadata(path, base):
    """Reuse only pip metadata bound to the original installed RTX wheel bytes."""
    expected = read(CANONICAL_LOCK)["source_install_report_sha256"]
    raw = Path(path).read_bytes()
    if (hashlib.sha256(raw).hexdigest() != expected
            or base.get("source_install_report_sha256") != expected):
        raise ValueError("Unrecognized base report")
    rows, cached = inventory(base["packages"]), {}
    for item in json.loads(raw)["install"]:
        meta, info = item["metadata"], item["download_info"]
        name = canonicalize_name(meta["name"])
        prior = rows.get(name)
        if prior and (meta["version"], info["url"], info["archive_info"]["hashes"]["sha256"]) == (
                prior["version"], prior["url"], prior["sha256"]):
            cached[name] = dict(prior, metadata_sha256=digest(meta),
                                metadata_source="installed_pip_report",
                                requires_python=meta.get("requires_python", ""),
                                requires_dist=meta.get("requires_dist", []),
                                provides_extra=meta.get("provides_extra", []))
    return cached


def _pip_candidate(requirement, folder):
    """Only ask the index for a named wheel. Never let pip follow unverified edges."""
    report = folder / "candidate.json"
    report.unlink(missing_ok=True)
    command = [
        sys.executable, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check",
        "--no-input", "install", "--dry-run", "--ignore-installed", "--no-deps",
        "--no-cache-dir", "--only-binary=:all:", "--index-url", "https://pypi.org/simple",
        "--implementation", "cp", "--python-version", "3.13.0", "--abi", "cp313",
        *("--platform=" + tag for tag in PLATFORMS),
        "--report", str(report), str(requirement),
    ]
    result = subprocess.run(
        command, env={**os.environ, "PIP_CONFIG_FILE": os.devnull},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1800,
    )
    if result.returncode:
        return None
    item, = read(report)["install"]
    info, meta = item["download_info"], item["metadata"]
    if item.get("is_yanked") or item.get("is_direct"):
        raise ValueError("Yanked or direct wheel candidate")
    row = {"name": canonicalize_name(meta["name"]), "version": meta["version"],
           "url": info["url"], "sha256": info["archive_info"]["hashes"]["sha256"]}
    artifact(row)
    if row["name"] != requirement.name or not requirement.specifier.contains(
        row["version"], prereleases=True
    ):
        raise ValueError("Wheel does not satisfy the requested constraint")
    return row


class _Wheels:
    def __init__(self, folder):
        self.folder = folder
        self.verified = {}
        self.candidate = lru_cache(maxsize=512)(self._candidate)
        # This bundled v2 lock already binds audited metadata to exact wheel bytes.
        # Most v1 profile artifacts are shared, including the large GPU wheels.
        bundled = validate_lock(read(_profile_path("team-nandi")))
        self.audited = inventory(bundled["packages"])

    def metadata(self, row):
        name = row["name"]
        artifact(row)
        key = name, row["version"], row["url"], row["sha256"]
        if key in self.verified:
            return self.verified[key]
        cached = self.audited.get(name)
        if (cached and cached["version"] == row["version"]
                and cached["sha256"] == row["sha256"]):
            # D3 pins a different approved mirror for identical NCCL bytes.
            verified = dict(cached, url=row["url"])
        else:
            verified = dict(row)
            with tempfile.TemporaryDirectory(dir=self.folder) as scratch:
                _download_metadata(verified, Path(scratch))
        _check_delta_metadata(verified)
        if not SpecifierSet(verified["requires_python"]).contains(TARGET["python_full_version"]):
            raise ValueError("Python 3.13 incompatible wheel: " + name)
        self.verified[key] = verified
        event = {"phase": "resolve", "completed": len(self.verified)}
        print("GT_PROGRESS " + json.dumps(event), flush=True)
        return verified

    def _candidate(self, requirement):
        row = _pip_candidate(requirement, self.folder)
        return self.metadata(row) if row else None


@dataclass(frozen=True)
class _Edge:
    requirement: Requirement
    related: bool


@dataclass(frozen=True)
class _Candidate:
    name: str
    version: str
    extras: frozenset
    related: bool
    row: dict = field(hash=False)


def _solve(wheels, base, requests, roots):
    # The target interpreter already requires pip. Use its backtracking engine,
    # but supply dependencies only from verified METADATA, never the index report.
    from pip._vendor.resolvelib import (
        AbstractProvider,
        BaseReporter,
        ResolutionImpossible,
        Resolver,
    )

    class Provider(AbstractProvider):
        frozen = True

        def identify(self, requirement_or_candidate):
            if isinstance(requirement_or_candidate, _Edge):
                return canonicalize_name(requirement_or_candidate.requirement.name)
            return canonicalize_name(requirement_or_candidate.name)

        def get_preference(self, identifier, **kwargs):
            return identifier not in requests, identifier in base, identifier

        def is_satisfied_by(self, requirement, candidate):
            req = requirement.requirement
            return ((not requirement.related or candidate.related)
                    and req.specifier.contains(candidate.version, prereleases=True)
                    and set(map(canonicalize_name, req.extras)) <= candidate.extras)

        def get_dependencies(self, candidate):
            for child in _dependencies(candidate.row, {"", *candidate.extras}):
                yield _Edge(child, candidate.related)

        def find_matches(self, identifier, requirements, incompatibilities):
            edges = list(requirements[identifier])
            related = any(edge.related for edge in edges)
            reqs = [edge.requirement for edge in edges]
            rejected = {c.version for c in incompatibilities[identifier]}
            extras = frozenset(canonicalize_name(e) for req in reqs for e in req.extras)
            spec = SpecifierSet(",".join(str(req.specifier) for req in reqs))
            prior = base.get(identifier)

            def choices():
                if prior and spec.contains(prior["version"], prereleases=True):
                    if (prior["version"] not in rejected
                            and extras <= set(map(canonicalize_name, prior["provides_extra"]))):
                        yield _Candidate(identifier, prior["version"], extras, related, prior)
                if not related or immutable(identifier):
                    return
                if self.frozen and prior and identifier not in requests:
                    return
                exclude = set(rejected)
                if prior:
                    exclude.add(prior["version"])
                while True:
                    req = Requirement(identifier + str(spec))
                    for version in exclude:
                        req.specifier &= "!=" + version
                    row = wheels.candidate(req)
                    if row is None:
                        return
                    exclude.add(row["version"])
                    if extras <= set(map(canonicalize_name, row["provides_extra"])):
                        yield _Candidate(identifier, row["version"], extras, related, row)

            return choices

    provider = Provider()
    edges = [_Edge(req, provider.identify(req) in requests) for req in map(Requirement, roots)]
    for frozen in (True, False):
        provider.frozen = frozen
        try:
            result = Resolver(provider, BaseReporter()).resolve(edges, max_rounds=1000)
            return [result.mapping[name].row for name in sorted(result.mapping)]
        except ResolutionImpossible as error:
            if not frozen:
                conflicts = sorted({provider.identify(c.requirement) for c in error.causes})
                raise ValueError(
                    "No compatible wheel or dependency conflict: " + ", ".join(conflicts)
                ) from None


def resolve_delta(profile: str, packages: dict[str, str], output: Path):
    """Resolve version constraints against a built-in profile without installing."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = {"status": "not_ready", "gpu_checked": False, "weights_downloaded": False,
             "lock_redeployment_verified": False}
    try:
        path = _profile_path(profile)
        state["profile"] = profile
        requests = _delta_requests(packages)
        if not target_host():
            state["diagnostic_code"] = "requires_linux_x86_64_cpython313"
            return state
        checksum = sha(path)
        original = inventory(read(path)["packages"])
        roots = _delta_roots(original, requests)
        with tempfile.TemporaryDirectory(prefix="wheels-", dir=output) as scratch:
            wheels = _Wheels(Path(scratch))
            base = {name: wheels.metadata(row) for name, row in original.items()}
            closure(list(base.values()), base)
            resolved = _solve(wheels, base, requests, roots)
        lock = {
            "format_version": 2, "status": "resolved", "profile": profile, "run": DELTA_RUN,
            "packages": resolved, "package_count": len(resolved), "root_requirements": roots,
            "target_environment": TARGET, "base_lock_sha256": checksum, "delta": packages,
            "spec_sha256": digest({"profile": profile, "packages": packages}),
            "target_marker_closure_verified": True, "immutable_stack_lock_sha256": checksum,
            "immutable_stack": protected_stack(resolved), "wheel_metadata_verified": True,
            "lock_redeployment_verified": False, "gpu_performance_verified": False,
            "quality_evaluated": False,
        }
        write(output / "lock.json", validate_lock(lock))
        state.update(status="resolved", lock_path=str(output / "lock.json"),
                     lock_sha256=sha(output / "lock.json"), package_count=len(resolved))
    except Exception as error:
        message = "Unable to resolve or verify wheel metadata"
        if type(error) is ValueError:
            message = str(error)
        elif isinstance(error, subprocess.TimeoutExpired):
            message = "Timed out selecting a compatible wheel"
        elif isinstance(error, ImportError):
            message = "Resolution requires pip with its bundled resolvelib"
        state.update(diagnostic_code="resolution_failed", error_type=type(error).__name__,
                     error=message)
    finally:
        write(output / "status.json", state)
    return state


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
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True,
                               timeout=1800)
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
                    "run": "explicit-wheel-resolution",
                    "packages": sorted(packages, key=lambda r: r["name"]),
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
