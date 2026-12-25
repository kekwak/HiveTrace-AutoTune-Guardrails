"""Explicit, isolated model environment setup; never modify an existing venv."""

import hashlib
import json
import os
import platform
import re
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import sysconfig
import tempfile
import time
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path

from .progress import check_stall, notice, remaining_stall, stage
from .resources import module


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


def _interval():
    check_stall()
    remaining = remaining_stall()
    return min(0.2, remaining) if remaining is not None else 0.2


def _event(line, operation):
    if not line.startswith(b"GT_PROGRESS ") or len(line) > 256:
        return
    try:
        value = json.loads(line[12:])
    except ValueError:
        return
    phases = {"resolve": ("resolve",), "install": ("download", "install", "check")}
    if not isinstance(value, dict) or value.get("phase") not in phases.get(operation, ()):
        return
    count = value.get("completed")
    if type(count) is int and count >= 0:
        stage("environment_" + value["phase"], completed=count)


def _watch(command, root, env, timeout):
    deadline = time.monotonic() + timeout

    def interval():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Model environment operation timed out")
        return min(remaining, _interval())

    # Keep pip and the resolver in our worker's process group, never the waiter's.
    with (
        subprocess.Popen(
            command,
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        ) as process,
        selectors.DefaultSelector() as selector,
    ):
        try:
            assert process.stdout is not None
            selector.register(process.stdout, selectors.EVENT_READ)
            pending = b""
            while True:
                if not selector.select(interval()):
                    continue
                block = os.read(process.stdout.fileno(), 65536)
                if not block:
                    break
                *lines, pending = (pending + block).split(b"\n")
                pending = pending[:257]
                for line in lines:
                    _event(line, command[3])
            while process.poll() is None:
                try:
                    process.wait(timeout=interval())
                except subprocess.TimeoutExpired:
                    pass
            interval()
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
        except BaseException:
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            raise


def _run(command, root, timeout=None):
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(name, None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    args = [str(arg) for arg in command]
    if timeout is None:
        timeout = 3900 if len(args) > 3 and args[3] in ("install", "resolve") else 120
    try:
        if len(args) > 3 and args[3] in {"install", "resolve", "verify"}:
            env["U1_OWNER_PID"] = str(os.getpid())
            return _watch(args, root, env, timeout)
        remaining = remaining_stall()
        return subprocess.run(
            args,
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=min(timeout, remaining) if remaining is not None else timeout,
        )
    except TimeoutError:
        raise
    except (OSError, subprocess.SubprocessError):
        check_stall()
        if len(args) > 3 and args[3] == "resolve":
            raise EnvironmentError(
                "Cannot resolve the requested packages against the pinned GPU stack",
                code="environment_setup_failed",
                action="Check constraints, wheel availability and connectivity; "
                "PyTorch, CUDA, cuDNN and Triton cannot be changed.",
            ) from None
        raise EnvironmentError(
            "Environment verification/setup failed; no existing venv was changed",
            code="environment_setup_failed",
            action="Check the pinned profile and Python installation before retrying.",
        ) from None


def _verify(directory, checksum, root, selected, origin, *, builtin=False, legacy=False):
    stage("environment_check")
    for item in (directory, directory / "venv", directory / "venv/bin", directory / "setup"):
        _safe(item, builtin=builtin)
    python = directory / "venv/bin/python"
    executable = python.resolve(strict=True)
    _safe(executable, file=True, builtin=True)
    saved = directory / "setup/lock.json"
    _safe(saved, file=True, builtin=builtin)
    if _sha(saved) != checksum:
        raise EnvironmentError("Environment lock differs; existing environments are never repaired")
    status = directory / "setup/status.json"
    profile = directory / "setup/profile.json"
    for item in (status, profile):
        _safe(item, file=True, builtin=builtin)
    state = _read(status)
    if "runtime" in state and str(executable) != state["runtime"]["base"]:
        raise EnvironmentError("Environment interpreter path differs from installed runtime")
    legacy_receipt = (
        legacy
        and origin == "bundled"
        and _read(saved).get("format_version") == 1
        and state.get("status") == "passed"
        and state.get("profile") == selected
        and state.get("cuda_primitive_passed") is True
    )
    if (
        not legacy_receipt
        and (state.get("status") != "installed" or state.get("inventory_verified") is not True)
    ) or state.get("lock_sha256") != checksum:
        raise EnvironmentError(
            "Environment setup is incomplete; existing environments are never repaired"
        )
    expected_profile = (
        {"profile": selected}
        if legacy_receipt
        else {"profile": selected, "custom_lock": origin == "custom"}
    )
    if _read(profile) != expected_profile:
        raise EnvironmentError("Installed profile does not match the requested lock")
    _run(
        [
            directory / "venv/bin/python",
            "-I",
            root / "tools/model_env_worker.py",
            "verify",
            directory,
            saved,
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


def _safe(path, *, file=False, builtin=False):
    info = path.lstat()
    owners = {os.getuid(), 0} if builtin else {os.getuid()}
    valid = stat.S_ISREG(info.st_mode) if file else stat.S_ISDIR(info.st_mode)
    if not valid or info.st_uid not in owners or info.st_mode & 0o022:
        raise EnvironmentError("Environment cache or path is unsafe")


def _parents(path, *, create=False, builtin=False):
    for parent in reversed((path, *path.parents)):
        if create and not parent.exists():
            parent.mkdir(mode=0o700, exist_ok=True)
        info = parent.lstat()
        # Shared sticky roots (e.g. /tmp) are safe above a private user directory.
        if stat.S_ISDIR(info.st_mode) and info.st_mode & stat.S_ISVTX and info.st_uid == 0:
            continue
        _safe(parent, builtin=True)
    _safe(path, builtin=builtin)


def _missing():
    raise EnvironmentError(
        "Model environment missing. Repeat the requested command with --setup-env",
        code="environment_missing",
        can_setup=True,
        action="Repeat the requested command with --setup-env",
    )


def _cache(setup):
    base = _absolute(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    path = base / f"guardrail-tuner-{os.getuid()}" / "environments"
    if not setup and not os.path.lexists(path):
        _missing()
    _parents(path, create=setup)
    _safe(path.parent)
    return path


@contextmanager
def _mutex(path, *, create):
    import fcntl

    if not create and not os.path.lexists(path):
        yield
        return
    flags = os.O_RDWR | os.O_CREAT if create else os.O_RDONLY
    fd = os.open(path, os.O_NOFOLLOW | os.O_NONBLOCK | flags, 0o600)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_nlink != 1
            or info.st_mode & 0o022
        ):
            raise EnvironmentError("Unsafe environment setup lock")
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                stage("environment_wait")
                time.sleep(_interval())
                check_stall()
        if not os.path.samestat(info, path.lstat()):
            raise EnvironmentError("Environment setup lock changed")
        stage("environment_check")
        yield


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _runtime_key(parent):
    return _digest(
        [
            str(parent),
            sys.version,
            sysconfig.get_config_var("SOABI"),
            platform.system(),
            platform.machine(),
            platform.libc_ver(),
            str(Path(sys.executable).resolve()),
        ]
    )


def _delta_lock(spec, base, root, setup):
    api = module("env_lock")
    cache = _cache(setup)
    base_sha = _sha(base)
    key = _digest([base_sha, spec, api.TARGET])
    destination = cache / ("request-" + key)

    def validate(folder):
        lock, binding = folder / "lock.json", folder / "binding.json"
        _safe(folder)
        _safe(lock, file=True)
        _safe(binding, file=True)
        if _read(binding) != {"request": key, "sha256": _sha(lock)}:
            raise EnvironmentError("Cached dependency lock differs from the saved request")
        data = api.validate_lock(_read(lock))
        if data["profile"] != spec["profile"] or data.get("base_lock_sha256") != base_sha:
            raise EnvironmentError("Resolved lock does not match the base profile")
        if data.get("run") != api.DELTA_RUN or data.get("delta") != spec["packages"]:
            raise EnvironmentError("Resolved lock does not match the requested packages")

    with _mutex(cache / f".request-{key}.lock", create=setup):
        if os.path.lexists(destination):
            validate(destination)
        else:
            if not setup:
                _missing()
            python = _installer(root)
            stage("environment_resolve")
            with tempfile.TemporaryDirectory(dir=cache) as scratch:
                request = Path(scratch) / "request.json"
                request.write_text(json.dumps(spec))
                output = Path(scratch) / "output"
                _run(
                    [
                        python,
                        "-I",
                        root / "tools/model_env_worker.py",
                        "resolve",
                        output,
                        request,
                    ],
                    root,
                )
                # Publish only the validated lock and binding, never pip logs or reports.
                ready = Path(scratch) / "ready"
                ready.mkdir(mode=0o700)
                source = output / "lock.json"
                _safe(source, file=True)
                source.rename(ready / "lock.json")
                binding = {"request": key, "sha256": _sha(ready / "lock.json")}
                (ready / "binding.json").write_text(json.dumps(binding))
                (ready / "binding.json").chmod(0o600)
                validate(ready)
                ready.rename(destination)
            notice(
                "Created environment lock: "
                + json.dumps(str(destination / "lock.json"))
                + " SHA256 "
                + binding["sha256"]
            )
    return destination / "lock.json"


def _changes(base, lock):
    def inventory(path):
        return {p["name"]: p["version"] for p in _read(path)["packages"]}

    before, after = inventory(base), inventory(lock)
    changes = [
        f"{name}: {before.get(name, 'absent')} -> {after.get(name, 'removed')}"
        for name in sorted(before.keys() | after.keys())
        if before.get(name) != after.get(name)
    ]
    notice("Environment changes: " + (", ".join(changes) or "none"))


_TARGET = "-linux-x86_64-cp313"
_CACHED = re.compile(r"([a-f0-9]{64})(?:-([a-f0-9]{64}))?" + _TARGET)


def _ensure(directory, lock, checksum, selected, origin, root, *, setup, builtin, legacy, base):
    if not setup and not os.path.lexists(directory.parent):
        _missing()
    _parents(directory.parent, create=setup, builtin=builtin)
    mutex = directory.parent / ("." + directory.name + ".lock")
    # A baked image is immutable and may run as a different user than the builder.
    with nullcontext() if builtin and not setup else _mutex(mutex, create=setup):
        marker = directory / "setup/ready.json"
        identity = {"path": str(directory), "sha256": checksum}
        if os.path.lexists(directory):
            _safe(directory, builtin=builtin)
            _safe(directory / "setup", builtin=builtin)
            if not legacy or os.path.lexists(marker):
                if not marker.exists():
                    raise EnvironmentError("Environment setup is incomplete; use a fresh path")
                _safe(marker, file=True, builtin=builtin)
                if _read(marker) != identity:
                    raise EnvironmentError("Environment path or lock differs; use a fresh path")
            _verify(
                directory,
                checksum,
                root,
                selected,
                origin,
                builtin=builtin,
                legacy=legacy and not os.path.lexists(marker),
            )
            return
        if not setup:
            _missing()
        python = _installer(root)
        if origin == "custom" and base:
            _changes(base, lock)
        else:
            notice(f"Installing {selected} from lock SHA256 {checksum}")
        stage("environment_install")
        # Reserve the final path before launching the installer. A failed mkdir
        # means another owner won the race and must never trigger cleanup.
        directory.mkdir(mode=0o700)
        owner = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        reserved = os.fstat(owner)
        try:
            # Never move a venv: its entry points and activation scripts embed this path.
            _run(
                [
                    python,
                    "-I",
                    root / "tools/model_env_worker.py",
                    "install",
                    directory,
                    lock,
                    selected,
                    checksum,
                    origin,
                    "--managed",
                    str(reserved.st_dev),
                    str(reserved.st_ino),
                ],
                root,
            )
            if not os.path.samestat(reserved, directory.lstat()):
                raise EnvironmentError("Reserved environment path changed")
            if _sha(lock) != checksum:
                raise EnvironmentError("Environment lock changed during setup")
            _verify(directory, checksum, root, selected, origin)
            if builtin:
                directory.chmod(0o755)
            pending = marker.with_suffix(".tmp")
            with pending.open("x") as stream:
                os.fchmod(stream.fileno(), 0o644 if builtin else 0o600)
                json.dump(identity, stream)
            pending.replace(marker)
        except BaseException:
            try:
                if os.path.samestat(reserved, directory.lstat()) and not os.path.lexists(marker):
                    shutil.rmtree(directory, ignore_errors=True)
            except OSError:
                pass  # Never hide the install error if the destination disappeared.
            raise
        finally:
            os.close(owner)


def _resolve_environment(config: dict, *, setup: bool = False) -> dict:
    result = deepcopy(config)
    stage("environment_check")
    module("v4_config").normalize_environment(result)
    root = _root()
    value = result["environment"]
    declared = result.get("environment_lock")
    data = _read_verified(declared) if "environment_lock" in result else {}
    portable = isinstance(value, dict)
    directory = None if portable else _absolute(value)
    cached = _CACHED.fullmatch(directory.name) if directory else None
    image = os.environ.get("GT_BUILTIN_ENV")
    image_path = Path(image) if image else None
    from_image = bool(image_path and directory == image_path)
    if portable:
        selected = value["profile"]
    elif from_image:
        selected = "team-rtx"
    elif cached and declared:
        selected = data["profile"]
        if cached[2] and selected == "custom":
            raise EnvironmentError("A custom lock requires an explicit environment path")
    elif cached or value in _PROFILES:
        trusted = _trusted_profile(result, root)
        if cached and not trusted:
            raise EnvironmentError("Cached environment has no matching trusted profile")
        if trusted and not cached and trusted != _PROFILES[value]:
            raise EnvironmentError("Environment path does not match the trusted preset")
        selected = trusted[0] if trusted else None
    else:
        selected = None

    managed = selected is not None
    if not managed and not declared:
        assert directory is not None
        if not (directory / "venv/bin/python").is_file():
            raise EnvironmentError(
                "Explicit environment missing; provide a compatible environment "
                "or an audited environment_lock and --setup-env",
                code="environment_missing",
                action="Provide an existing environment or configure a verified environment_lock.",
            )
        result["environment"] = str(directory)
        return result

    api = module("env_lock")
    # Trust the lock without turning an explicit destination into a managed path.
    if not managed and declared and data.get("format_version") == 1:
        trusted = _trusted_profile(result, root)
        if not trusted:
            raise EnvironmentError("Legacy lock differs from the trusted preset")
        selected = trusted[0]
    base = (
        root / "env" / (api.PROFILES[selected] + ".lock.json") if selected in api.PROFILES else None
    )
    origin = "bundled"
    delta = portable and value.get("packages")
    if declared:
        lock = _absolute(declared["path"])
        checksum = declared["sha256"]
        if not base or _sha(base) != checksum:
            if data.get("format_version") != 2:
                raise EnvironmentError("Legacy lock differs from the trusted preset")
            api.validate_lock(data)
            if selected and selected != data["profile"]:
                raise EnvironmentError("Environment lock does not match selected profile")
            selected = data["profile"]
            origin = "custom"
    elif delta:
        lock = _delta_lock(value, base, root, setup)
        checksum = _sha(lock)
        origin = "custom"
    else:
        lock = base
        checksum = _sha(lock)

    builtin = False
    legacy = bool(cached and not cached[2]) or not managed
    if cached and cached[1] != checksum:
        raise EnvironmentError("Cached environment identity differs from the trusted lock")
    if managed and selected == "team-rtx" and origin == "bundled" and image_path:
        if not image_path.is_absolute():
            raise EnvironmentError("GT_BUILTIN_ENV must be an absolute path")
        directory, builtin, setup, legacy = image_path, True, False, False
    elif (
        managed
        and not cached
        and setup
        and selected == "team-rtx"
        and origin == "bundled"
        and (build := os.environ.get("GT_BUILD_ENV"))
    ):
        if not Path(build).is_absolute():
            raise EnvironmentError("GT_BUILD_ENV must be an absolute path")
        directory, builtin = Path(build), True
    elif managed:
        if not cached or cached[2]:
            parent = _cache(setup)
            directory = parent / (checksum + "-" + _runtime_key(parent) + _TARGET)

    assert directory is not None
    _ensure(
        directory,
        lock,
        checksum,
        selected,
        origin,
        root,
        setup=setup,
        builtin=builtin,
        legacy=legacy,
        base=base,
    )
    result["environment"] = str(directory)
    if portable or declared:
        result["environment_lock"] = {
            "path": str(directory / "setup/lock.json"),
            "sha256": checksum,
        }
    return result


def _read_verified(declared):
    path = _absolute(declared["path"])
    if path.is_symlink() or not path.is_file():
        raise EnvironmentError("environment_lock SHA256 mismatch or file missing")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != declared["sha256"]:
        raise EnvironmentError("environment_lock SHA256 mismatch or file missing")
    return json.loads(payload)


def resolve_environment(config: dict, *, setup: bool = False) -> dict:
    """Resolve a full v4 config or standalone variant without changing its shape.

    Historical profiles never gain environment_lock. Explicit custom CPU paths
    keep their existing execution behavior. Failures expose safe code/action
    attributes without paths, package inventories, or subprocess output.
    """
    try:
        return _resolve_environment(config, setup=setup)
    except (EnvironmentError, TimeoutError):
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        raise EnvironmentError("Environment resources are unavailable or incompatible") from None
