"""Trusted CPU-only setup helper; invoked by absolute path with isolated Python."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from followup.team_lock import requirements, verify_python  # noqa: E402


def main():
    command, directory, lock_path, *options = sys.argv[1:]
    directory, lock_path = Path(directory), Path(lock_path)
    payload = lock_path.read_bytes()
    lock = json.loads(payload)
    python = directory / "venv/bin/python"
    if command == "verify":
        verify_python(lock, python)
        return
    if command != "install":
        raise ValueError("Unknown environment operation")
    selected, checksum, origin = options
    if origin not in ("bundled", "custom"):
        raise ValueError("Unknown lock origin")
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError("Environment lock changed before installation")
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
    for index, args in enumerate(commands):
        with (folder / (str(index) + ".log")).open("x") as log:
            subprocess.run(
                args,
                cwd=ROOT,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=3600 if index == 1 else 120,
            )
    verify_python(lock, python)
    (folder / "status.json").write_text(
        json.dumps(
            {
                "status": "installed",
                "inventory_verified": True,
                "lock_sha256": checksum,
                "gpu_checked": False,
                "gpu_verified_for_models": False,
            }
        )
    )


if __name__ == "__main__":
    main()
