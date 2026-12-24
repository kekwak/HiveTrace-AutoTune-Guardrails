"""CPU-only environment setup: local wheels, process control, and lock reuse."""

import hashlib
import io
import json
import subprocess
import sys
import time
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest
import test_model_env
from test_env_lock import package

from guardrail_tuner import model_env as env
from guardrail_tuner import progress
from u1_benchmark import env_lock
from u1_benchmark.v4_evidence import check_requested_lock

ROOT = test_model_env.ROOT
mock_installer = test_model_env.installer


@pytest.fixture(autouse=True)
def private_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("GT_BUILTIN_ENV", raising=False)
    monkeypatch.delenv("GT_BUILD_ENV", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


@pytest.fixture
def resolver(monkeypatch, mock_installer):
    calls = []
    install = env._run

    def run(command, root):
        if command[3] != "resolve":
            return install(command, root)
        assert command[0] == "/trusted/python3.13"
        spec = json.loads(command[5].read_text())
        calls.append(spec)
        rows = [
            dict(
                row,
                metadata_sha256="a" * 64,
                requires_dist=[],
                provides_extra=[],
                requires_python=">=3.10",
            )
            for row in env._read(env_lock.CANONICAL_LOCK)["packages"]
        ]
        rows.extend([package(requires_dist=["related==2.0"]), package("related", "2.0")])
        sha = env._sha(env_lock.CANONICAL_LOCK)
        lock = dict(
            format_version=2,
            status="resolved",
            run=env_lock.DELTA_RUN,
            profile=spec["profile"],
            delta=spec["packages"],
            packages=rows,
            base_lock_sha256=sha,
            immutable_stack_lock_sha256=sha,
            spec_sha256=env_lock.digest(spec),
            target_environment=env_lock.TARGET,
            immutable_stack=env_lock.protected_stack(rows),
            package_count=len(rows),
            root_requirements=sorted([row["name"] for row in rows[:-2]] + ["demo==1.0"]),
            target_marker_closure_verified=True,
            wheel_metadata_verified=True,
        )
        command[4].mkdir()
        (command[4] / "lock.json").write_text(json.dumps(lock))

    monkeypatch.setattr(env, "_run", run)
    return calls


def test_default_and_profile_are_independent_of_weights(mock_installer):
    cfg = {"variant": {"weights": {"repo": "unseen"}}}
    result = env.resolve_environment(cfg, setup=True)
    assert "environment" not in cfg
    assert mock_installer[0][4] == Path(result["environment"])
    assert mock_installer[0][6] == "team-rtx"
    assert env.resolve_environment(result) == result
    assert env.resolve_environment({})["environment"] == result["environment"]
    config = {"environment": {"profile": "team-gliclass"}}
    other = env.resolve_environment(config, setup=True)
    assert other["environment"] != result["environment"]
    assert mock_installer[-1][6] == "team-gliclass"
    assert env.resolve_environment(other) == other
    with pytest.raises(env.EnvironmentError, match="lock differs"):
        env.resolve_environment(
            dict(config, environment_lock=result["environment_lock"]), setup=True
        )
    assert len(mock_installer) == 2


def test_image_precedes_cache_and_keeps_build_path(monkeypatch, tmp_path, mock_installer):
    directory = tmp_path / "opt/team-rtx"
    monkeypatch.setenv("GT_BUILD_ENV", str(directory))
    built = env.resolve_environment({"environment": {"profile": "team-rtx"}}, setup=True)
    monkeypatch.delenv("GT_BUILD_ENV")
    monkeypatch.setenv("GT_BUILTIN_ENV", str(directory))
    monkeypatch.setattr(env, "_cache", lambda *_: pytest.fail("touched disk cache"))
    assert str(directory) == built["environment"]
    assert env.resolve_environment({}) == built == env.resolve_environment(built)
    assert env.resolve_environment(env._read(ROOT / "configs/v4/koala.json"))["environment"] == str(
        directory
    )
    assert len(mock_installer) == 1


def test_normalized_delta_reuse_transfer_and_integrity(
    monkeypatch, tmp_path, mock_installer, resolver
):
    notices = []
    monkeypatch.setattr(env, "notice", lambda text: notices.append((len(mock_installer), text)))
    request = {"environment": {"packages": {"Demo": "== 1.0"}}}
    with pytest.raises(env.EnvironmentError, match="--setup-env"):
        env.resolve_environment(request)
    assert not (tmp_path / "cache").exists()
    result = env.resolve_environment(request, setup=True)
    check_requested_lock(result)
    spec = {"profile": "team-rtx", "packages": {"demo": "==1.0"}}
    assert resolver == [spec]
    assert env.resolve_environment({"environment": spec}) == result
    assert env.resolve_environment(result) == result
    assert len(mock_installer) == 1
    saved = next((tmp_path / "cache").glob("**/request-*/lock.json"))
    assert any(n == 0 and str(saved) in msg for n, msg in notices)
    assert any(n == 0 and "related: absent -> 2.0" in msg for n, msg in notices)
    copy = tmp_path / "transfer.json"
    copy.write_bytes(saved.read_bytes())
    saved.write_text("{}")
    with pytest.raises(env.EnvironmentError, match="lock differs"):
        env.resolve_environment(request, setup=True)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "other"))
    cfg = {"environment_lock": dict(result["environment_lock"], path=str(copy))}
    fresh = env.resolve_environment(cfg, setup=True)
    assert fresh["environment"] != result["environment"]
    check_requested_lock(fresh)
    assert resolver == [spec] and len(mock_installer) == 2


def test_cache_permissions_and_ready_marker(monkeypatch, mock_installer):
    result = env.resolve_environment({}, setup=True)
    directory = Path(result["environment"])
    directory.chmod(0o777)
    with pytest.raises(env.EnvironmentError, match="unsafe"):
        env.resolve_environment({}, setup=True)
    directory.chmod(0o700)
    marker = directory / "setup/ready.json"
    marker.unlink()
    with pytest.raises(env.EnvironmentError, match="incomplete"):
        env.resolve_environment({}, setup=True)
    assert len(mock_installer) == 1
    monkeypatch.setattr(env, "_runtime_key", lambda _: "a" * 64)
    with pytest.raises(env.EnvironmentError, match="--setup-env"):
        env.resolve_environment({})
    assert env.resolve_environment({}, setup=True) != result
    assert len(mock_installer) == 2


def test_stall_propagates_and_does_not_publish(mock_installer, monkeypatch):
    original = env._run
    failure = progress.StallTimeout("environment_install", 1, 1)

    def interrupt(*args):
        original(*args)
        raise failure

    monkeypatch.setattr(env, "_run", interrupt)
    with pytest.raises(progress.StallTimeout) as exc:
        env.resolve_environment({}, setup=True)
    assert exc.value is failure
    assert not mock_installer[0][4].exists()


def test_two_processes_share_one_install(tmp_path):
    script = """
import json, sys
from pathlib import Path
from guardrail_tuner import model_env as env

env._installer = lambda root: "fixture"
def run(command, root):
    if command[3] == "verify":
        return
    directory, lock, profile, checksum = command[4:8]
    with Path(sys.argv[1]).open("x") as stream:
        stream.write(str(directory))
    assert directory.is_dir() and not any(directory.iterdir())
    print("installing", flush=True)
    input()
    (directory / "venv/bin").mkdir(parents=True)
    (directory / "venv/bin/python").touch()
    setup = directory / "setup"
    setup.mkdir()
    (setup / "lock.json").write_bytes(lock.read_bytes())
    (setup / "profile.json").write_text(json.dumps({"profile": profile, "custom_lock": False}))
    (setup / "status.json").write_text(json.dumps(
        {"status": "installed", "inventory_verified": True, "lock_sha256": checksum}))
env._run = run
def stage(name, completed=None):
    if name == "environment_wait":
        print("waiting", flush=True)
env.stage = stage
print(env.resolve_environment({}, setup=True)["environment"])
"""
    marker = tmp_path / "installed"

    def start():
        return subprocess.Popen(
            [sys.executable, "-c", script, marker],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    with start() as owner:
        try:
            assert owner.stdout.readline().strip() == "installing"
            with start() as waiter:
                try:
                    assert waiter.stdout.readline().strip() == "waiting"
                    result, _ = owner.communicate("\n", timeout=5)
                    other, _ = waiter.communicate(timeout=5)
                    assert result.strip() == other.splitlines()[-1] == marker.read_text()
                    assert owner.returncode == waiter.returncode == 0
                finally:
                    waiter.kill()
        finally:
            owner.kill()


def test_waiter_timeout_leaves_other_process_in_control(tmp_path):
    lock = tmp_path / "mutex"
    script = """
import fcntl, sys
with open(sys.argv[1], "xb") as stream:
    fcntl.flock(stream, fcntl.LOCK_EX)
    print("locked", flush=True)
    input()
"""
    with subprocess.Popen(
        [sys.executable, "-I", "-c", script, lock], stdout=subprocess.PIPE, stdin=subprocess.PIPE
    ) as owner:
        try:
            assert owner.stdout.readline() == b"locked\n"
            with progress.session(0.1, quiet=True), pytest.raises(progress.StallTimeout) as exc:
                with env._mutex(lock, create=False):
                    pytest.fail("waiter took the lock")
            assert exc.value.phase == "environment_wait"
            assert owner.poll() is None and lock.exists()
        finally:
            owner.communicate(b"\n", timeout=5)
    assert owner.returncode == 0


def test_parent_monitors_silent_worker_and_filters_stdout(monkeypatch, capsys):
    events = []
    monkeypatch.setattr(env, "stage", lambda name, completed: events.append((name, completed)))
    script = """
import os, time
assert int(os.environ['U1_OWNER_PID']) == os.getppid()
assert os.getpid() == os.getsid(0)
print('private', flush=True)
print('GT_PROGRESS {"phase":"resolve","completed":true}', flush=True)
print('GT_PROGRESS {"phase":"resolve","completed":2}', flush=True)
time.sleep(5)
"""
    with progress.session(1, quiet=True), pytest.raises(progress.StallTimeout):
        env._run([sys.executable, "-c", script, "resolve"], ROOT)
    assert events == [("environment_resolve", 2)]
    assert "private" not in "".join(capsys.readouterr())


def test_real_wheel_progress_without_pip_output(tmp_path, monkeypatch, capsys):
    # Exercise actual socket reads, sha256, pip and RECORD creation without an index or GPU.
    pytest.importorskip("pip")
    buf = io.BytesIO()
    dist = "demo-1.0.dist-info/"
    with zipfile.ZipFile(buf, "w") as wheel:
        wheel.writestr("demo.py", "#" + "z" * (2 * 1024 * 1024))
        wheel.writestr(dist + "METADATA", "Metadata-Version: 2.1\nName: demo\nVersion: 1.0\n")
        tags = "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        wheel.writestr(dist + "WHEEL", tags)
        wheel.writestr(dist + "RECORD", "demo.py,,\n")
    payload = buf.getvalue()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload[:1024])
            time.sleep(0.25)
            self.wfile.write(payload[1024:])

        def log_message(self, *args):
            pass

    lock = tmp_path / "lock.json"
    row = package(sha256=hashlib.sha256(payload).hexdigest())
    lock.write_text(json.dumps({"run": "fixture", "packages": [row], "package_count": 1}))
    directory = tmp_path / "fresh"
    script = """
import sys, urllib.request
sys.path.insert(0, str(__import__("pathlib").Path.cwd()))
from tools import model_env_worker as worker
port = sys.argv.pop()
def local(url, **kwargs):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    response = opener.open("http://127.0.0.1:" + port, **kwargs)
    response.url = url
    return response
worker.urlopen = local
if sys.platform != "linux" or sys.version_info[:2] != (3, 13):
    from followup.team_lock import verify_inventory
    def inventory(lock, python):
        query = "import importlib.metadata as m; print(m.version('demo'))"
        v = worker.subprocess.check_output([python, "-I", "-c", query], text=True).strip()
        verify_inventory(lock, {"demo": v})
    worker.verify_python = inventory
worker.main()
"""
    events = []
    monkeypatch.setattr(env, "stage", lambda name, completed: events.append((name, completed)))
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            env._run(
                [
                    sys.executable,
                    "-c",
                    script,
                    "install",
                    directory,
                    lock,
                    "team-rtx",
                    env._sha(lock),
                    "custom",
                    "--managed",
                    str(server.server_port),
                ],
                ROOT,
            )
        finally:
            server.shutdown()
            thread.join()
    counts = [count for phase, count in events if phase == "environment_download"]
    assert 0 < counts[1] < counts[-1] == len(payload)
    assert ("environment_install", 1) in events
    assert ("environment_check", 1) in events
    assert not "".join(capsys.readouterr())
    assert env._read(directory / "setup/status.json")["inventory_verified"] is True


def test_cleanup_does_not_remove_replacement(monkeypatch, mock_installer, tmp_path):
    replacement = []

    def replaced(command, root):
        reserved = command[4]
        reserved.rename(tmp_path / "original")
        reserved.mkdir()
        replacement.append(reserved / "user-data")
        replacement[0].write_text("unrelated")
        raise env.EnvironmentError("interrupted")

    monkeypatch.setattr(env, "_run", replaced)
    with pytest.raises(env.EnvironmentError, match="interrupted"):
        env.resolve_environment({}, setup=True)
    assert replacement[0].read_text() == "unrelated"


def test_absolute_timeout_wins_even_with_progress():
    script = """
import json, time
for i in range(80):
    print('GT_PROGRESS', json.dumps({'phase':'resolve','completed':i}), flush=True)
    time.sleep(.05)
"""
    with progress.session(2, quiet=True), pytest.raises(TimeoutError, match="timed out"):
        env._run([sys.executable, "-c", script, "resolve"], ROOT, timeout=0.4)
