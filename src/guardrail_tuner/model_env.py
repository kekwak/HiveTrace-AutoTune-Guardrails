"""Explicit, isolated model environment setup; never modify an existing venv."""

import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path


class EnvironmentError(ValueError):
    """An environment is absent, incompatible, or could not be installed."""

    def __init__(self, message, *, code="environment_incompatible", action=None, can_setup=False):
        super().__init__(message)
        self.code = code
        self.can_setup = can_setup
        self.action = action or "Provide a compatible explicit environment; no automatic repairs."


_PROFILES = {
    "/workspace/u1-env": ("team-rtx", "team_rtx"),
    "/workspace/u1-env-d3": ("team-d3", "team_d3"),
    "/workspace/u1-six-rtx-env": ("team-rtx", "team_rtx"),
    "/workspace/u1-six-gliclass-env": ("team-gliclass", "team_gliclass"),
    "/workspace/u1-six-nandi-env": ("team-nandi", "team_nandi"),
}


def _root():
    from .resources import root

    return root().resolve()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _absolute(path):
    return Path(os.path.abspath(Path(path).expanduser()))


def _trusted_profile(config, root):
    spec = config.get("baseline", config.get("variant", {}))
    if not isinstance(spec, dict):
        return None
    matches = set()
    from .u1_bridge import _preset_documents

    for preset in _preset_documents(root).values():
        baseline = preset.get("baseline", {})
        if (
            preset.get("mode") == "baseline"
            and preset.get("candidate") is None
            and baseline.get("adapter") == spec.get("adapter")
            and baseline.get("weights") == spec.get("weights")
            and preset.get("environment") in _PROFILES
        ):
            matches.add(_PROFILES[preset["environment"]])
    if len(matches) > 1:
        raise EnvironmentError("Ambiguous trusted environment profile; specify environment_lock")
    return next(iter(matches), None)


def _run(command, root, timeout=120):
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(name, None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    try:
        return subprocess.run(
            [str(arg) for arg in command],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        raise EnvironmentError(
            "Environment verification/setup failed; no existing venv was changed",
            code="environment_setup_failed",
            action="Check the pinned profile and Python installation before retrying.",
        ) from None


def _verify(directory, lock, root):
    if directory.is_symlink() or not (directory / "venv/bin/python").is_file():
        raise EnvironmentError("Environment is incomplete or unsafe")
    saved = directory / "setup/lock.json"
    if not saved.is_file() or _sha(saved) != _sha(lock):
        raise EnvironmentError("Environment lock differs; existing environments are never repaired")
    status = directory / "setup/status.json"
    if status.is_file() and _read(status).get("status") not in ("installed", "passed"):
        raise EnvironmentError(
            "Environment setup is incomplete; existing environments are never repaired"
        )
    _run(
        [
            directory / "venv/bin/python",
            "-I",
            root / "tools/model_env_worker.py",
            "verify",
            directory,
            lock,
        ],
        root,
    )


def _installer(root):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise EnvironmentError("Pinned profiles require Linux x86_64 / CPython 3.13; no fallback")
    candidates = [sys.executable, getattr(sys, "_base_executable", None)]
    # Only inspect conventional system locations, never cwd or arbitrary PATH entries.
    candidates.extend(
        shutil.which("python3.13", path=directory)
        for directory in ("/usr/local/bin", "/usr/bin", "/bin")
    )
    seen = set()
    for python in candidates:
        if not python or python in seen:
            continue
        seen.add(python)
        try:
            _run(
                [
                    python,
                    "-I",
                    "-B",
                    "-c",
                    "import sys, platform, pip, venv; "
                    "assert sys.implementation.name == 'cpython' "
                    "and sys.version_info[:2] == (3, 13); "
                    "assert sys.platform == 'linux' and platform.machine() == 'x86_64'; "
                    "assert callable(venv.EnvBuilder)",
                ],
                root,
            )
            _run(
                [
                    python,
                    "-I",
                    "-B",
                    "-m",
                    "pip",
                    "--isolated",
                    "--disable-pip-version-check",
                    "--python",
                    python,
                    "--version",
                ],
                root,
            )
        except EnvironmentError:
            continue
        return python
    raise EnvironmentError(
        "No compatible Linux x86_64 CPython 3.13 with venv and pip --python support; "
        "no existing venv was changed",
        code="environment_setup_failed",
        action="Install CPython 3.13 with venv and pip supporting --python in /usr/local/bin "
        "or /usr/bin, or run the CLI with such an interpreter; then retry --setup-env.",
    )


def _private_directory(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    _check_directory(path)


def _check_directory(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise EnvironmentError("Unsafe environment cache/parent")


def _resolve_environment(config: dict, *, setup: bool = False) -> dict:
    """Return the same config shape, binding managed environments to their lock.

    Explicit existing paths without a lock retain the legacy execution contract
    (including custom CPU fixtures). Only packaged preset placeholders are moved
    to the cache. An explicit environment_lock is always checked, never repaired.
    """
    result = deepcopy(config)
    root = _root()
    original = result["environment"]
    declared = result.get("environment_lock")
    directory = _absolute(original)
    cached = bool(re.fullmatch(r"[a-f0-9]{64}-linux-x86_64-cp313", directory.name))
    profile = (
        _trusted_profile(result, root) if original in _PROFILES or declared or cached else None
    )
    if cached and not profile and not declared:
        raise EnvironmentError("Cached environment has no matching trusted profile")
    managed = original in _PROFILES and profile is not None
    if cached and profile and not declared:
        _, name = profile
        expected = _sha(root / "env" / (name + ".lock.json")) + "-linux-x86_64-cp313"
        if directory.name != expected:
            raise EnvironmentError("Cached environment identity differs from the trusted lock")
        managed = True
    if not declared and not managed:
        if not (directory / "venv/bin/python").is_file():
            raise EnvironmentError(
                "Explicit environment missing; provide a compatible environment "
                "or an audited environment_lock and --setup-env",
                code="environment_missing",
                action="Provide an existing environment or configure a verified environment_lock.",
            )
        result["environment"] = str(directory)
        return result

    origin = "bundled"
    if declared:
        lock = _absolute(declared["path"])
        if not lock.is_file() or _sha(lock) != declared["sha256"]:
            raise EnvironmentError("environment_lock SHA256 mismatch or file missing")
        lock_data = _read(lock)
        if lock_data.get("format_version") == 1 and profile:
            selected, name = profile
            if _sha(root / "env" / (name + ".lock.json")) != declared["sha256"]:
                raise EnvironmentError("Legacy lock differs from the trusted preset")
        else:
            if lock_data.get("format_version") != 2:
                raise EnvironmentError("Custom setup requires an audited resolved v2 lock")
            from .resources import module

            module("env_lock").validate_lock(lock_data)
            selected = lock_data["profile"]
            origin = "custom"
    else:
        assert profile is not None  # Non-managed paths returned above.
        selected, name = profile
        lock = root / "env" / (name + ".lock.json")
        lock_data = _read(lock)
    checksum = _sha(lock)
    if managed and not cached:
        cache = _absolute(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        directory = cache / "guardrail-tuner/environments" / (checksum + "-linux-x86_64-cp313")
    if directory.exists() or directory.is_symlink():
        if managed:
            for parent in (
                directory.parent,
                directory.parent.parent,
                directory.parent.parent.parent,
            ):
                _check_directory(parent)
        _verify(directory, lock, root)
    elif not setup:
        raise EnvironmentError(
            "Model environment missing. Repeat the requested command with --setup-env",
            code="environment_missing",
            can_setup=True,
            action="Repeat the requested command with --setup-env",
        )
    else:
        python = _installer(root)
        if managed and not cached:
            _private_directory(cache)
            _private_directory(cache / "guardrail-tuner")
        _private_directory(directory.parent)
        import fcntl

        mutex = directory.parent / ("." + directory.name + ".lock")
        fd = os.open(mutex, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "a") as stream:
            info = os.fstat(stream.fileno())
            if info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode) or info.st_mode & 0o022:
                raise EnvironmentError("Unsafe environment setup lock")
            fcntl.flock(stream, fcntl.LOCK_EX)
            if directory.exists() or directory.is_symlink():
                _verify(directory, lock, root)
            else:
                with tempfile.TemporaryDirectory(prefix=".setup-", dir=directory.parent) as temp:
                    staging = Path(temp) / "environment"
                    _run(
                        [
                            python,
                            "-I",
                            root / "tools/model_env_worker.py",
                            "install",
                            staging,
                            lock,
                            selected,
                            checksum,
                            origin,
                        ],
                        root,
                        timeout=3900,
                    )
                    if _sha(lock) != checksum:
                        raise EnvironmentError("Environment lock changed during setup")
                    _verify(staging, lock, root)
                    staging.rename(directory)
        _verify(directory, lock, root)
    result["environment"] = str(directory)
    if managed:
        saved_profile = _read(directory / "setup/profile.json")
        if saved_profile != {"profile": selected, "custom_lock": origin == "custom"}:
            raise EnvironmentError("Installed profile does not match the requested lock")
    if declared:
        result["environment_lock"] = {
            "path": str(directory / "setup/lock.json"),
            "sha256": checksum,
        }
    return result


def resolve_environment(config: dict, *, setup: bool = False) -> dict:
    """Resolve a full v4 config or standalone variant without changing its shape.

    Historical profiles never gain environment_lock. Explicit custom CPU paths
    keep their existing execution behavior. Failures expose safe code/action
    attributes without paths, package inventories, or subprocess output.
    """
    try:
        return _resolve_environment(config, setup=setup)
    except EnvironmentError:
        raise
    except (OSError, ValueError):
        raise EnvironmentError("Environment resources are unavailable or incompatible") from None
