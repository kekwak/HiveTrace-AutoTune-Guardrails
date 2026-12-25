"""Trusted CPU-only setup helper; invoked by absolute path with isolated Python."""

import hashlib
import json
import os
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from followup.team_lock import HOSTS, requirements, verify_python  # noqa: E402


def _progress(phase, completed):
    print("GT_PROGRESS", json.dumps({"phase": phase, "completed": completed}), flush=True)


def _download(lock, folder):
    completed = 0
    last = time.monotonic()
    local = []
    _progress("download", 0)
    for row in lock["packages"]:
        url = urlsplit(row["url"])
        filename = unquote(url.path.rsplit("/", 1)[-1])
        if (
            url.scheme != "https"
            or url.hostname not in HOSTS
            or filename != Path(filename).name
            or not filename.endswith(".whl")
        ):
            raise ValueError("Invalid wheel URL")
        target = folder / filename
        digest = hashlib.sha256()
        with urlopen(row["url"], timeout=120) as response, target.open("xb") as stream:
            final = urlsplit(response.url)
            if final.scheme != "https" or final.hostname not in HOSTS:
                raise ValueError("Unexpected wheel redirect")
            while chunk := response.read1(1024 * 1024):
                stream.write(chunk)
                digest.update(chunk)
                completed += len(chunk)
                if time.monotonic() - last >= 0.2:
                    _progress("download", completed)
                    last = time.monotonic()
        if digest.hexdigest() != row["sha256"]:
            raise ValueError("Wheel hash mismatch")
        _progress("download", completed)
        local.append(dict(row, url=target.as_uri()))
    return dict(lock, packages=local)


def _installed(directory):
    # pip writes RECORD last. A fresh pip-less venv has no prior distributions.
    return sum(1 for _ in directory.glob("venv/lib/python*/site-packages/*.dist-info/RECORD"))


def _observe_install(directory, stop):
    previous = 0
    while not stop.wait(0.25):
        count = _installed(directory)
        if count > previous:
            _progress("install", count)
            previous = count


def _runtime():
    return {
        "python": sys.version,
        "abi": sysconfig.get_config_var("SOABI"),
        "base": str(Path(sys._base_executable).resolve()),
    }


def main():
    from u1_benchmark.process import watch_parent

    watch_parent()
    command, directory, lock_path, *options = sys.argv[1:]
    if command == "resolve":
        # The selected 3.13 interpreter may have pip but not the CLI's dependencies.
        # Keep the fallback confined to this isolated resolver process.
        from importlib.util import find_spec

        if find_spec("packaging") is None:
            from pip._vendor import packaging

            sys.modules["packaging"] = packaging
        from u1_benchmark.env_lock import resolve_delta

        os.umask(0o077)
        spec = json.loads(Path(lock_path).read_bytes())
        state = resolve_delta(spec["profile"], spec["packages"], Path(directory))
        if state["status"] != "resolved":
            raise ValueError("Resolution failed")
        return
    directory, lock_path = Path(directory), Path(lock_path)
    payload = lock_path.read_bytes()
    lock = json.loads(payload)
    python = directory / "venv/bin/python"
    if command == "verify":
        state = json.loads((directory / "setup/status.json").read_bytes())
        if sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != directory / "venv":
            raise ValueError("Wrong virtual environment")
        if state.get("runtime", _runtime()) != _runtime():
            raise ValueError("Incompatible interpreter")
        verify_python(lock, python)
        return
    if command != "install":
        raise ValueError("Unknown environment operation")
    selected, checksum, origin, *mode = options
    if origin not in ("bundled", "custom"):
        raise ValueError("Unknown lock origin")
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError("Environment lock changed before installation")
    managed = mode[:1] == ["--managed"]
    if managed:
        os.umask(0o022)
    if managed and len(mode) > 1:
        current = directory.lstat()
        if mode[1:] != [str(current.st_dev), str(current.st_ino)] or any(directory.iterdir()):
            raise ValueError("Environment reservation is no longer valid")
    else:
        directory.mkdir(mode=0o700)
    folder = directory / "setup"
    folder.mkdir()
    (folder / "lock.json").write_bytes(payload)
    (folder / "profile.json").write_text(
        json.dumps({"profile": selected, "custom_lock": origin == "custom"})
    )
    req = folder / "requirements.txt"
    req.write_text(requirements(lock))
    commands = [
        [sys.executable, "-I", "-m", "venv", "--without-pip", str(directory / "venv")],
        [
            sys.executable,
            "-I",
            "-m",
            "pip",
            "--isolated",
            "--disable-pip-version-check",
            "--python",
            str(python),
            "install",
            "--no-cache-dir",
            "--no-deps",
            "--require-hashes",
            "--only-binary=:all:",
            "-r",
            str(req),
            "--report",
            str(folder / "install.json"),
        ],
        [sys.executable, "-I", "-m", "pip", "--isolated", "--python", str(python), "check"],
    ]

    def run(args, timeout=120):
        subprocess.run(
            args,
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )

    run(commands[0])
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        if managed:
            wheels = Path(scratch)
            local = _download(lock, wheels)
            local_req = wheels / "wheels.txt"
            local_req.write_text(requirements(local))
            install = commands[1]
            install[install.index("-r") + 1] = str(local_req)
            install.append("--no-index")
        _progress("install", 0)
        stop = threading.Event()
        observer = threading.Thread(target=_observe_install, args=(directory, stop), daemon=True)
        observer.start()
        try:
            run(commands[1], timeout=3600)
        finally:
            stop.set()
            observer.join()
        _progress("install", _installed(directory))
    _progress("check", 0)
    run(commands[2])
    _progress("check", 1)
    verify_python(lock, python)
    (folder / "status.json").write_text(
        json.dumps(
            {
                "status": "installed",
                "runtime": _runtime(),
                "inventory_verified": True,
                "lock_sha256": checksum,
                "gpu_checked": False,
                "gpu_verified_for_models": False,
            }
        )
    )


if __name__ == "__main__":
    main()
