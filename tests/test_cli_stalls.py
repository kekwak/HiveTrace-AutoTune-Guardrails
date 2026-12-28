"""Real subprocesses and simulated silence; no GPU, network or model weights."""

import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_u1_cli_integration import plan

from guardrail_tuner import cli, eval_quality, model_env, progress, standard_data
from guardrail_tuner import u1_bridge as bridge
from u1_benchmark import cli_events
from u1_benchmark.precision import PrecisionError


@pytest.mark.parametrize("primary", [None, ValueError("primary inference failure")])
def test_runner_context_preserves_primary_failure(primary):
    from guardrail_tuner.jsonl_process import PersistentJSONLRunner

    cleanup = RuntimeError("private child cleanup detail")
    runner = PersistentJSONLRunner.__new__(PersistentJSONLRunner)
    runner.close = Mock(side_effect=cleanup)
    expected = primary if primary is not None else cleanup
    with pytest.raises(type(expected)) as caught:
        with runner:
            if primary is not None:
                raise primary
    assert caught.value is expected
    runner.close.assert_called_once_with()


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal status")
def test_post_kill_interrupt_cannot_hide_failed_close():
    from guardrail_tuner.jsonl_process import PersistentJSONLRunner

    runner = PersistentJSONLRunner.__new__(PersistentJSONLRunner)
    runner.closed = False
    runner._response_received = True
    runner.process = Mock(stdin=Mock(), stdout=None, stderr=None)
    runner.process.poll.side_effect = [None, -signal.SIGKILL, -signal.SIGKILL]
    runner.process.wait.side_effect = [subprocess.TimeoutExpired("worker", 1), -signal.SIGKILL]
    runner._stop = Mock()
    runner.requests = Mock()
    runner.thread = Mock(ident=None)
    interrupt = threading.Event()
    runner.on_exit = interrupt.set
    with pytest.raises(RuntimeError, match="during shutdown"):
        runner.close(deadline=time.monotonic(), force_requested=interrupt.is_set)
    assert interrupt.is_set()
    assert runner._stop.call_args_list[0].kwargs == {"force": True}


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal status")
def test_worker_killed_by_unexpected_term_after_eof_is_not_success():
    from guardrail_tuner.jsonl_process import PersistentJSONLRunner

    script = """
import os, signal, sys
signal.signal(signal.SIGTERM, signal.SIG_DFL)
input()
print('{}', flush=True)
sys.stdin.read()
os.kill(os.getpid(), signal.SIGTERM)
"""
    runner = PersistentJSONLRunner([sys.executable, "-u", "-c", script], 5)
    with pytest.raises(RuntimeError, match="during shutdown"), runner:
        assert runner.run({"operation": "predict"}) == {}
    assert runner.process.returncode == -signal.SIGTERM
    with pytest.raises(ValueError, match="closed"):
        runner.run({"operation": "predict"})


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal status")
def test_interrupt_during_worker_shutdown_reaps_child_before_propagating(monkeypatch):
    from guardrail_tuner.jsonl_process import PersistentJSONLRunner

    script = """
import signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
input()
print('{}', flush=True)
time.sleep(30)
"""
    runner = PersistentJSONLRunner([sys.executable, "-u", "-c", script], 5)
    wait = runner.process.wait
    try:
        assert runner.run({"operation": "predict"}) == {}

        def interrupt_once(*, timeout):
            monkeypatch.setattr(runner.process, "wait", wait)
            raise KeyboardInterrupt

        monkeypatch.setattr(runner.process, "wait", interrupt_once)
        with pytest.raises(KeyboardInterrupt):
            runner.close()
        assert runner.process.returncode == -signal.SIGKILL
        assert not runner.thread.is_alive()
    finally:
        if runner.process.poll() is None:
            runner.process.kill()
            wait(timeout=5)


def test_runner_start_failure_survives_cleanup_failure(monkeypatch):
    from guardrail_tuner import jsonl_process

    primary = RuntimeError("thread quota exhausted")
    thread = Mock(start=Mock(side_effect=primary))
    monkeypatch.setattr(jsonl_process.subprocess, "Popen", Mock())
    monkeypatch.setattr(jsonl_process.threading, "Thread", Mock(return_value=thread))
    close = Mock(side_effect=RuntimeError("private child cleanup detail"))
    monkeypatch.setattr(jsonl_process.PersistentJSONLRunner, "close", close)
    with pytest.raises(RuntimeError) as caught:
        jsonl_process.PersistentJSONLRunner(["unused"], 10)
    assert caught.value is primary
    close.assert_called_once_with()


@pytest.mark.parametrize("returncode", [1, -signal.SIGKILL, None, True, "private return code"])
def test_native_run_close_failure_has_safe_shutdown_status(
    monkeypatch, tmp_path, capsys, returncode
):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(bridge, "read_document", lambda _: {"execution": {"version": 2}})
    monkeypatch.setattr(bridge, "execution", lambda *args: {})
    monkeypatch.setattr(cli, "resolve_environment", lambda cfg, **kw: cfg)
    runtime = SimpleNamespace(
        predict=Mock(return_value=[{"label": "OK"}]),
        metadata={},
        runner=SimpleNamespace(process=SimpleNamespace(poll=lambda: returncode)),
        close=Mock(side_effect=RuntimeError("private child cleanup detail")),
    )
    monkeypatch.setattr(bridge, "load_native", lambda _: runtime)
    monkeypatch.setattr(sys, "argv", ["gt", "run", "--config", "plan.json", "--text", "first"])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 1
    streams = capsys.readouterr()
    failure = json.loads(streams.out)
    diagnostic = Path(failure["diagnostic_path"]).read_text()
    stored = json.loads(diagnostic)
    assert failure["phase"] == stored["phase"] == "shutdown"
    assert failure["error_type"] == stored["error_type"] == "RuntimeError"
    for record in (failure, stored):
        if type(returncode) is int:
            assert record["returncode"] == returncode
        else:
            assert "returncode" not in record
    assert "private child cleanup detail" not in streams.out + streams.err + diagnostic
    assert "private return code" not in streams.out + streams.err + diagnostic
    runtime.predict.assert_called_once_with(["first"])
    runtime.close.assert_called_once_with()


@pytest.mark.parametrize("timed_out", [False, True])
def test_native_timeout_snapshot_does_not_change_other_worker_error_precedence(timed_out):
    from guardrail_tuner.jsonl_process import WorkerRequestTimeout

    runtime = bridge.NativeInference.__new__(bridge.NativeInference)
    runtime.diagnostics = []
    timeout = {"kind": "error", "code": "timeout", "phase": "inference"}
    error = WorkerRequestTimeout(timeout) if timed_out else ValueError("transport EOF")
    if timed_out:
        runtime.receive_diagnostic(timeout)
    runtime.receive_diagnostic(
        {
            "kind": "error",
            "code": "runtime_failure",
            "phase": "complete",
            "error_type": "RuntimeError",
        }
    )
    runtime.receive_diagnostic({"kind": "error", "code": "worker_response", "phase": "unknown"})
    with progress.session(10, True):
        progress.stage("worker_start")
        failure = runtime.worker_failure(error).record
    assert failure["code"] == ("timeout" if timed_out else "runtime_failure")
    assert failure["phase"] == ("inference" if timed_out else "complete")
    assert failure["error_type"] == ("UnknownError" if timed_out else "RuntimeError")


@pytest.mark.parametrize("bad", ["-1", "0", "NaN", "inf", "-inf"])
def test_invalid_limits(bad):
    with pytest.raises(ValueError):
        progress.seconds(bad)


@pytest.mark.parametrize("failure,expected", [(None, [1, 2, 3]), (2, [1])])
def test_native_quality_progress_only_for_saved_batches(tmp_path, failure, expected):
    from test_u1_quality_batches import (
        CFG,
        OutOfMemoryError,
        PassthroughPrecision,
        QualityAdapter,
        quality_rows,
    )

    from u1_benchmark import v4_worker

    rows, guard = quality_rows(7), PassthroughPrecision()
    adapter = QualityAdapter(rows, guard)
    adapter.fail_batch = failure
    events = []
    outcome = pytest.raises(OutOfMemoryError) if failure else nullcontext()
    with cli_events.Observation(on_stage=events.append), outcome:
        v4_worker.quality(
            adapter, rows, {**CFG, "quality_batch_size": 3}, guard, {}, tmp_path, lambda: None
        )
    assert [e["completed"] for e in events if "completed" in e] == expected
    assert "PRIVATE" not in json.dumps(events)


@pytest.mark.parametrize("limit,seconds", [(10, 2), (0.5, 0.125)])
def test_speed_batch_progress_resets_stall_outside_timer(monkeypatch, limit, seconds):
    from u1_benchmark import v4_worker

    now = 0.0
    clock = SimpleNamespace(
        monotonic=lambda: now, time=lambda: now, perf_counter_ns=lambda: int(now * 1e9)
    )
    monkeypatch.setattr(progress, "time", clock)
    monkeypatch.setattr(v4_worker, "time", clock)
    monkeypatch.setenv("U1_CLI_PROGRESS", "1")
    observation = cli_events.Observation(on_stage=progress.evaluation_event, stall_timeout=limit)
    counts = {"warmup": [], "latency": []}

    def receive(record):
        nonlocal now
        if "completed" in record:
            counts[record["phase"]].append(record["completed"])
            now += 0.03125  # Event delivery must not add time to the measured batch.
        observation.receive(record)

    monkeypatch.setattr(cli_events, "_append", receive)

    def request(group):
        nonlocal now
        now += seconds
        progress.check_stall()
        return [{"label": "safe"} for _ in group]

    rows = [{"id": "a", "text": "demo", "index": {"input_sha256": "0" * 64, "total_tokens": 1}}]
    plans = v4_worker.smoke_plans(rows, 1) * 2
    adapter = SimpleNamespace(prepare_batch_backend=Mock(), request_batch=request, compile_count=0)
    guard = SimpleNamespace(call=lambda fn, *args: fn(*args))
    result = {}
    with progress.session(limit, True):
        v4_worker.latency(
            adapter, rows, {"batches": plans}, guard, result, Mock(), Mock(), progress.check_stall
        )
        assert counts["warmup"] == list(range(1, 21))
        assert counts["latency"] == list(range(1, 7))
        assert [row["latency_ms"] for row in result["rows"]] == [seconds * 1000] * 6
        now += limit
        with pytest.raises(progress.StallTimeout, match="latency"):
            progress.check_stall()


def test_observer_polls_before_short_deadline():
    observer = cli_events.Observation(on_stage=progress.evaluation_event, stall_timeout=0.05)
    assert 0 < observer.poll_seconds < 0.05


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
    stored = json.loads(Path(failure["diagnostic_path"]).read_text())
    for field in ("code", "phase", "elapsed_seconds", "stall_timeout_seconds"):
        assert stored[field] == failure[field]
    assert "--stall-timeout" in streams.err and "Checking configuration" not in streams.err
    if flags:
        assert json.loads((dest / "quality/status.json").read_text())["status"] == "incomplete"
    if flags == ["--quality"]:
        assert failure["speed"]["complete"] and (dest / "report.json").exists()


def test_worker_stall_persists_stage_and_cell(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    clock = [0]
    monkeypatch.setattr(progress, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def stalled(*args):
        progress.evaluation_event(
            {
                "kind": "stage",
                "phase": "latency",
                "variant": "candidate",
                "bucket": "B2",
                "batch_size": 4,
                "completed": 1,
            }
        )
        clock[0] = 11
        progress.check_stall()

    monkeypatch.setattr(bridge, "evaluate", stalled)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gt",
            "eval",
            "--config",
            "plan.json",
            "--output",
            str(tmp_path / "run"),
            "--stall-timeout",
            "10",
        ],
    )
    with pytest.raises(SystemExit) as err:
        cli.main()
    assert err.value.code == 1
    failure = json.loads(capsys.readouterr().out)
    stored = json.loads(Path(failure["diagnostic_path"]).read_text())
    assert stored["phase"] == failure["phase"] == "latency"
    assert stored["variant"] == "candidate" and stored["bucket"] == "B2"
    assert stored["batch_size"] == 4
    assert stored["elapsed_seconds"] == failure["elapsed_seconds"] == 11
    assert stored["stall_timeout_seconds"] == failure["stall_timeout_seconds"] == 10


def test_stall_diagnostic_rejects_arbitrary_content():
    record = cli_events.sanitize(
        {
            "kind": "error",
            "code": "stall_timeout",
            "phase": "PRIVATE",
            "elapsed_seconds": float("nan"),
            "stall_timeout_seconds": "PRIVATE",
        }
    )
    assert record["phase"] == "unknown"
    assert "elapsed_seconds" not in record and "stall_timeout_seconds" not in record


@pytest.mark.parametrize("extra", [[], ["--text", "PRIVATE"]])
def test_empty_messages_never_waits_or_sets_up(monkeypatch, tmp_path, capsys, extra):
    path = tmp_path / "plan.json"
    bridge.write_document(path, plan())
    args = ["gt", "run", "--config", str(path), "--variant", "baseline", "--messages", ""]
    monkeypatch.setattr(sys, "argv", args + extra)
    monkeypatch.setattr(sys, "stdin", Mock(read=Mock(side_effect=AssertionError)))
    monkeypatch.setattr(cli, "resolve_environment", Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit) as err:
        cli.main()
    assert err.value.code == 1
    failure = json.loads(capsys.readouterr().out)
    assert failure["code"] == "invalid_configuration"
    assert "--messages" in failure["action"]


def test_empty_messages_exits_with_stdin_still_open(tmp_path):
    path = tmp_path / "plan.json"
    bridge.write_document(path, plan())
    command = [
        sys.executable,
        "-m",
        "guardrail_tuner",
        "run",
        "--config",
        str(path),
        "--variant",
        "baseline",
        "--messages",
        "",
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            assert child.wait(timeout=10) == 1
            assert not child.stdin.closed
            assert "--messages" in json.load(child.stdout)["action"]
        finally:
            if child.poll() is None:
                child.kill()


def test_run_keeps_native_timeout_and_secondary_precision_failure(monkeypatch, tmp_path, capsys):
    path = tmp_path / "plan.json"
    bridge.write_document(path, plan())
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    args = ["gt", "run", "--config", str(path), "--variant", "baseline", "--text", "PRIVATE"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(cli, "resolve_environment", lambda c, **kw: c)
    drift = PrecisionError("PRIVATE")
    assert cli_events.error_record(drift)["error_type"] == "PrecisionError"
    drift.operation_error = TimeoutError("PRIVATE")
    error = cli_events.NativeFailure(cli_events.error_record(drift, phase="inference"))
    monkeypatch.setattr(bridge, "run_native", Mock(side_effect=error))
    with pytest.raises(SystemExit) as err:
        cli.main()
    assert err.value.code == 1
    streams = capsys.readouterr()
    failure = json.loads(streams.out)
    stored = Path(failure["diagnostic_path"]).read_text()
    for record in (failure, json.loads(stored)):
        assert (record["phase"], record["code"]) == ("inference", "timeout")
        assert record["error_type"] == "TimeoutError"
        assert record["precision_error_type"] == "PrecisionError"
    assert "PRIVATE" not in streams.out + streams.err + stored
    unsafe = {**error.record, "precision_error_type": "PRIVATE"}
    assert "precision_error_type" not in cli_events.sanitize(unsafe)


def test_rejected_input_is_not_startup_failure(monkeypatch, tmp_path, capsys):
    path = tmp_path / "plan.json"
    bridge.write_document(path, plan())
    args = ["gt", "run", "--config", str(path), "--variant", "baseline", "--text", "PRIVATE"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(cli, "resolve_environment", lambda c, **kw: c)
    monkeypatch.setattr(bridge, "run_native", Mock(side_effect=bridge.InputRejected()))
    with pytest.raises(SystemExit) as err:
        cli.main()
    assert err.value.code == 1
    streams = capsys.readouterr()
    failure = json.loads(streams.out)
    assert failure["phase"] == "validation"
    assert failure["code"] == "unsupported_input"
    assert failure["error_type"] == "InputRejected"
    assert "PRIVATE" not in streams.out + streams.err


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


def test_download_counts_only_current_file_positive_bytes(monkeypatch):
    now = [1.0]
    monkeypatch.setattr(progress, "time", SimpleNamespace(monotonic=lambda: now[0]))
    bars = []

    def download(tqdm_class):
        with tqdm_class(disable=True) as bar:
            if not bars:
                bars.append(bar)
                return
            now[0] += 10
            bars[0].update(1)
            assert progress.remaining_stall() == 50
            bar.update(10)
            now[0] += 2
            bar.update(0)
            assert progress.remaining_stall() == 58
            now[0] += 59
            bar.update(20)
            progress.check_stall()

    with progress.session(60, True):
        progress.hub_download(download)
        with pytest.raises(progress.StallTimeout, match="download"):
            progress.hub_download(download)


def test_xet_progress_distinguishes_network_and_reconstruction(monkeypatch, capsys):
    now = [0.0]
    monkeypatch.setattr(progress, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def download(tqdm_class):
        with (
            tqdm_class(name="huggingface_hub.xet_get.transfer") as network,
            tqdm_class(name="huggingface_hub.xet_get") as local,
        ):
            now[0] += 15
            network.update(125)
            now[0] += 15
            local.update(256)
            assert progress.remaining_stall() == 20

    with progress.session(20, False):
        progress.hub_download(download)
    assert "125 bytes received, 256 bytes reconstructed" in capsys.readouterr().err


@pytest.mark.parametrize("fail", [False, True])
def test_real_hub_download_observes_bytes_and_restores_hook(tmp_path, monkeypatch, capsys, fail):
    from huggingface_hub import file_download as hub

    now = [1.0]
    monkeypatch.setattr(progress, "time", SimpleNamespace(monotonic=lambda: now[0]))
    original = hub._get_progress_bar_context
    sha = "a" * 40
    metadata = ("https://example.invalid/PRIVATE", "b" * 40, sha, 4, None, None)
    monkeypatch.setattr(hub, "_get_metadata_or_catch_error", lambda **kw: metadata)
    monkeypatch.setattr(hub, "hf_raise_for_status", lambda response: None)

    def chunks(**kwargs):
        for _ in range(4):
            now[0] += 16
            progress.check_stall()
            yield b"x"
            assert progress.remaining_stall() == 25
            if fail:
                raise ValueError("fixture")

    response = SimpleNamespace(
        status_code=200, headers={"Content-Length": "4"}, iter_bytes=chunks, iter_content=chunks
    )
    if hasattr(hub, "http_stream_backoff"):
        monkeypatch.setattr(hub, "http_stream_backoff", lambda **kw: nullcontext(response))
    else:
        monkeypatch.setattr(hub, "_request_wrapper", lambda **kw: response)
    outcome = pytest.raises(ValueError, match="fixture") if fail else nullcontext()
    with progress.session(25, False), outcome:
        path = progress.hub_download(
            hub.hf_hub_download,
            "owner/dataset",
            "PRIVATE.json",
            repo_type="dataset",
            token=False,
            revision=sha,
            cache_dir=tmp_path,
        )
        assert Path(path).read_bytes() == b"xxxx"
    assert hub._get_progress_bar_context is original
    streams = capsys.readouterr()
    assert not streams.out and "PRIVATE" not in streams.err
    if not fail:
        assert streams.err.count("bytes received") == 2


@pytest.mark.parametrize("quiet", [False, True])
def test_series_counts_are_rate_limited_and_do_not_extend_stalls(monkeypatch, capsys, quiet):
    now = [1.0]
    monkeypatch.setattr(progress, "time", SimpleNamespace(monotonic=lambda: now[0]))
    event = {"phase": "latency", "variant": "candidate", "bucket": "B1", "batch_size": 8}
    with progress.session(45, quiet):
        progress.evaluation_event(event)
        for i in range(1, 13):
            now[0] += 5
            progress.evaluation_event(dict(event, completed=i))
        now[0] += 31
        progress.evaluation_event(dict(event, completed=12))
        assert progress.remaining_stall() == 14
        now[0] += 14
        with pytest.raises(progress.StallTimeout):
            progress.check_stall()
    streams = capsys.readouterr()
    assert not streams.out
    if quiet:
        assert not streams.err
    else:
        assert streams.err.count("batches completed") == 2
        expected = "latency variant=candidate bucket=B1 batch_size=8: 12 batches completed"
        assert expected in streams.err


def test_quality_progress_spans_both_variants(tmp_path, monkeypatch, capsys):
    from guardrail_tuner.quality import QualityRow

    now = [1.0]
    monkeypatch.setattr(progress, "time", SimpleNamespace(monotonic=lambda: now[0]))
    rows = [QualityRow("1", "PRIVATE", "safe"), QualityRow("2", "PRIVATE", "unsafe")]
    monkeypatch.setattr(eval_quality, "load_rows", lambda adapter: (rows, {}))

    def predict(inputs, **kwargs):
        progress.stage("request")
        now[0] += 15
        progress.stage("inference")
        return [{"label": "OK"}]

    runtime = SimpleNamespace(predict=predict, close=lambda: None)
    monkeypatch.setattr(eval_quality, "load_native", lambda config: runtime)
    cfg = {"variant": {"adapter": "koala"}}
    with progress.session(None, False):
        eval_quality.run_quality((cfg, cfg), tmp_path / "output")
    text = capsys.readouterr().err
    assert "2 predictions completed" in text and "4 predictions completed" in text
    assert "PRIVATE" not in text and "Processing request" not in text
