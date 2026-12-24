"""Real subprocesses and simulated silence; no GPU, network or model weights."""

import io
import json
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from test_u1_cli_integration import plan

from guardrail_tuner import cli, eval_quality, model_env, progress, standard_data
from guardrail_tuner import u1_bridge as bridge
from u1_benchmark import cli_events


@pytest.mark.parametrize("bad", ["-1", "0", "NaN", "inf", "-inf"])
def test_invalid_limits(bad):
    with pytest.raises(ValueError):
        progress.seconds(bad)


def test_no_false_progress(monkeypatch, capsys):
    clock = [0]
    monkeypatch.setattr(progress, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    with progress.session(10, True):
        progress.stage("data")
        progress.evaluation_event({"phase": "latency", "completed": 1})
        clock[0] = 7
        progress.evaluation_event({"phase": "latency", "completed": 2})
        clock[0] = 16
        progress.evaluation_event({"phase": "latency", "completed": 2})
        progress.evaluation_event({"phase": "load", "operation": 2})
        progress.evaluation_event({"phase": "unknown"})
        assert progress.remaining_stall() == 1
        clock[0] = 18
        progress.stage("archive")
        with pytest.raises(progress.StallTimeout, match="latency"):
            progress.check_stall()
        progress.idle()
        clock[0] += 100
        assert progress.remaining_stall() is None
    assert capsys.readouterr() == ("", "")


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="POSIX parent I/O")
@pytest.mark.parametrize("flags", [[], ["--quality"], ["--quality-only"]])
def test_parent_io_stall(monkeypatch, tmp_path, capsys, flags):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    path, dest = tmp_path / "plan.json", tmp_path / "output"
    bridge.write_document(path, plan())
    monkeypatch.setattr(model_env, "resolve_environment", lambda cfg, **kw: cfg)
    monkeypatch.setattr(
        eval_quality, "quality_plan", lambda _: ({"variant": {"adapter": "koala"}}, {})
    )

    def blocked(*a):
        time.sleep(2)
        pytest.fail("stalled read was not interrupted")

    def speed(*a):
        dest.mkdir()
        (dest / "report.json").write_text('{"complete":true}')
        return {"complete": True, "status": "inconclusive"}

    monkeypatch.setattr(standard_data, "prepare_data", blocked)
    monkeypatch.setattr(eval_quality, "load_rows", blocked)
    if flags:
        monkeypatch.setattr(bridge, "evaluate", speed)
        monkeypatch.setattr(bridge, "display_report", lambda *a: {})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gt",
            "eval",
            "--config",
            str(path),
            "--output",
            str(dest),
            "--quiet",
            "--stall-timeout",
            "0.25",
            *flags,
        ],
    )
    with pytest.raises(SystemExit) as err:
        cli.main()
    assert err.value.code == 1
    streams = capsys.readouterr()
    failure = json.loads(streams.out)
    assert failure["code"] == "stall_timeout" and failure["phase"] == "data"
    assert failure["stall_timeout_seconds"] == 0.25 and failure["elapsed_seconds"] >= 0.25
    assert "--stall-timeout" in streams.err and "Checking configuration" not in streams.err
    if flags:
        assert json.loads((dest / "quality/status.json").read_text())["status"] == "incomplete"
    if flags == ["--quality"]:
        assert failure["speed"]["complete"] and (dest / "report.json").exists()


def test_stdin_is_not_an_active_worker(monkeypatch, tmp_path, capsys):
    path = tmp_path / "plan.json"
    bridge.write_document(path, plan())

    class Input(io.StringIO):
        def read(self):
            assert progress.remaining_stall() is None
            return "PRIVATE"

    monkeypatch.setattr(sys, "stdin", Input())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gt",
            "run",
            "--config",
            str(path),
            "--variant",
            "baseline",
            "--stall-timeout",
            "30",
        ],
    )
    monkeypatch.setattr(cli, "resolve_environment", lambda c, **kw: c)
    monkeypatch.setattr(bridge, "run_native", lambda c, inputs: {"outputs": []})
    assert cli.main() == 0
    streams = capsys.readouterr()
    assert json.loads(streams.out) == {"outputs": []}
    assert "stdin" in streams.err and "PRIVATE" not in streams.err + streams.out


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_orphan_group_loses_both_worker_and_sampler():
    # Both descendants inherit the pipe. EOF confirms that both have stopped.
    worker = """
from u1_benchmark.process import watch_parent
import subprocess, sys, time
watch_parent()
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(8)"])
print("ready", flush=True)
time.sleep(8)
"""
    parent = """
import os, subprocess, sys, time
subprocess.Popen([sys.executable, "-c", sys.argv[1]], start_new_session=True,
                 env={**os.environ, "U1_OWNER_PID": str(os.getpid())})
time.sleep(8)
"""
    with subprocess.Popen([sys.executable, "-c", parent, worker], stdout=subprocess.PIPE) as owner:
        try:
            assert owner.stdout.readline() == b"ready\n"
        finally:
            owner.kill()
        owner.communicate(timeout=3)


def test_quiet_eval_stops_its_process(monkeypatch, tmp_path):
    monkeypatch.setattr(bridge, "_python", lambda _: sys.executable)
    native = subprocess.Popen
    children = []

    def start(command, **kw):
        proc = native([sys.executable, "-c", "import time; time.sleep(10)"], **kw)
        children.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", start)
    with (
        progress.session(0.2, True),
        cli_events.Observation(quiet=True, on_stage=progress.evaluation_event),
    ):
        assert os.environ["U1_CLI_PROGRESS"] == "1"
        with pytest.raises(progress.StallTimeout):
            bridge._evaluate_worker(
                tmp_path / "plan", tmp_path, None, {"environment": "test", "timeout_seconds": 5}
            )
    assert len(children) == 1 and children[0].poll() is not None


@pytest.mark.parametrize("operation", ["_worker_v4", "_runtime_v4"])
def test_isolated_stages_receive_their_real_owner(operation, tmp_path):
    from u1_benchmark.process import invoke

    script = """
import os
assert os.getpid() == os.getsid(0)
assert int(os.environ['U1_OWNER_PID']) == os.getppid()
"""
    invoke([sys.executable, "-c", script, operation], tmp_path / "worker.log", 5)


@pytest.mark.skipif(os.name != "posix", reason="POSIX pipe")
def test_blocked_stderr_does_not_delay_shutdown():
    code = """
from guardrail_tuner import progress
import time
with progress.session(1, False):
    progress.notice("x" * 2000000)
    time.sleep(0.05)
    progress.diagnostic("shutdown")
"""
    with subprocess.Popen([sys.executable, "-c", code], stderr=subprocess.PIPE) as child:
        try:
            assert child.wait(timeout=4) == 0
        finally:
            if child.poll() is None:
                child.kill()


@pytest.mark.skipif(os.name != "posix", reason="POSIX pipe")
def test_unavailable_eval_diagnostics_do_not_block_on_full_stderr():
    code = """
import os
from unittest.mock import patch
from guardrail_tuner import progress
from u1_benchmark import cli_events

os.set_blocking(2, False)
try:
    while True:
        os.write(2, b"x" * 4096)
except BlockingIOError:
    pass
os.set_blocking(2, True)
with (
    progress.session(0.3, True),
    patch.object(cli_events.tempfile, "TemporaryDirectory", side_effect=OSError),
):
    with cli_events.Observation(on_warning=progress.diagnostic) as observation:
        assert observation.warning
        with patch.object(cli_events.Path, "mkdir", side_effect=OSError):
            assert cli_events.persist({}, progress.diagnostic) is None
"""
    with subprocess.Popen([sys.executable, "-c", code], stderr=subprocess.PIPE) as child:
        try:
            assert child.wait(timeout=4) == 0
        finally:
            if child.poll() is None:
                child.kill()


def test_download_counts_bytes_not_callback_invocations(monkeypatch):
    def download(tqdm_class):
        return tqdm_class(disable=True)

    pytest.importorskip("huggingface_hub.utils.tqdm")
    now = [1.0]
    monkeypatch.setattr(progress, "time", SimpleNamespace(monotonic=lambda: now[0]))
    with progress.session(60, True):
        progress.stage("download")
        bar = download(**progress.hub_options(download))
        with bar:
            bar.update(10)
            first = progress.remaining_stall()
            now[0] += 2
            bar.update(0)
            assert progress.remaining_stall() < first
            bar.update(20)
            assert progress.remaining_stall() == 60
