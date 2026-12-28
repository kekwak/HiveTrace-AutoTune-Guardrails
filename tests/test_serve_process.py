"""Loopback tests of the real CLI and its disposable inference process."""

import asyncio
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup")


_RUNTIME = (
    r"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

root = Path(os.environ["GT_PROCESS_FIXTURE"])

def record(kind, **fields):
    event = dict(kind=kind, pid=os.getpid(), pgid=os.getpgrp(), at=time.monotonic(), **fields)
    with (root / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(event) + "\n")

def spawn_descendant():
    subprocess.Popen([sys.executable, "-S", "-c", """
    + repr("""
import json
import os
import signal
import sys
import time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with open(sys.argv[1], "a") as stream:
    stream.write(json.dumps(dict(kind="descendant", pid=os.getpid(),
                               pgid=os.getpgrp(), at=time.monotonic())) + "\\n")
while True:
    time.sleep(1)
""")
    + r""", str(root / "events.jsonl")])

def hang():
    signal.signal(signal.SIGTERM, lambda *_: record("term"))
    spawn_descendant()
    while True:
        time.sleep(1)

class Runtime:
    def predict(self, inputs):
        record("predict", inputs=inputs)
        if inputs == ["fail"]:
            raise NotImplementedError("private inference detail")
        if inputs == ["hang"] or inputs == [[{"role": "user", "content": "hang"}]]:
            hang()
        if inputs == ["slow"]:
            time.sleep(7)
        if isinstance(inputs[0], list):
            return [{"label": "OK"}]
        return [{"label": "OK", "logits": [1.0, 0.0]} for _ in inputs]

    def rule_report(self):
        return {"applied": ["c8"], "skipped": {}}

    def close(self):
        record("close")
        if os.environ["GT_PROCESS_MODE"] == "child_ignores_term":
            # A fully unresponsive worker neither exits on EOF nor handles TERM.
            while True:
                time.sleep(1)
        if os.environ["GT_PROCESS_MODE"] in ("child_slow_close", "load_failure_slow_close"):
            time.sleep(3 if os.environ["GT_PROCESS_MODE"] == "load_failure_slow_close" else 2)
            record("cleanup_done")

def load(config):
    signal.signal(signal.SIGTERM, signal.SIG_IGN
                  if os.environ["GT_PROCESS_MODE"] == "child_ignores_term" else signal.SIG_DFL)
    record("load")
    if os.environ["GT_PROCESS_MODE"] == "load_hang":
        hang()
    if os.environ["GT_PROCESS_MODE"] == "idle_child":
        spawn_descendant()
    return Runtime()

"""
)

_SITECUSTOMIZE = (
    _RUNTIME
    + """
if os.environ["GT_PROCESS_MODE"] == "no_threads":
    import threading
    start = threading.Thread.start
    def guarded_start(self):
        if (root / "exhausted").exists():
            raise RuntimeError("can't start new thread")
        return start(self)
    threading.Thread.start = guarded_start

if os.environ["GT_PROCESS_MODE"] == "blocked_diagnostics" and "serve" in sys.argv:
    stderr = sys.stderr
    class StalledDiagnosticSink:
        def write(self, text):
            if text.startswith("U1_DIAGNOSTIC "):
                record("diagnostic_blocked")
                while True:
                    time.sleep(1)
            return stderr.write(text)

        def flush(self):
            stderr.flush()

        def isatty(self):
            return False

    sys.stderr = StalledDiagnosticSink()

if os.environ["GT_PROCESS_MODE"] in (
    "runner_close_error", "runtime_close_error", "both_close_errors", "unconfirmed_stop"
) and "serve" in sys.argv:
    from guardrail_tuner.jsonl_process import PersistentJSONLRunner, WorkerDeadlineExceeded
    from guardrail_tuner.u1_bridge import NativeInference

    runner_close = PersistentJSONLRunner.close
    runtime_close = NativeInference.close

    def fail_runner_close(self, **kwargs):
        runner_close(self, **kwargs)
        if os.environ["GT_PROCESS_MODE"] == "unconfirmed_stop":
            raise WorkerDeadlineExceeded("Worker process termination was not confirmed")
        if os.environ["GT_PROCESS_MODE"] in ("runner_close_error", "both_close_errors"):
            raise OSError("runner cleanup failed")

    def fail_runtime_close(self):
        record("runtime_close")
        try:
            runtime_close(self)
        finally:
            if os.environ["GT_PROCESS_MODE"] in ("runtime_close_error", "both_close_errors"):
                raise RuntimeError("runtime cleanup failed")

    PersistentJSONLRunner.close = fail_runner_close
    NativeInference.close = fail_runtime_close
"""
)


def _v2_config(fixture, *, native_session=False):
    # Replace only the locked interpreter with a CPU fixture speaking native JSONL.
    interpreter = fixture / "venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text(
        f"#!{sys.executable}\n"
        + _RUNTIME
        + """
for line in sys.stdin:
    req = json.loads(line)
    started = time.monotonic()
    def stage(phase):
        print("U1_DIAGNOSTIC " + json.dumps(dict(kind="stage", phase=phase,
              operation=req["diagnostic_operation"], elapsed_seconds=time.monotonic()-started)),
              file=sys.stderr, flush=True)
    if req["operation"] == "load":
        stage("load")
        runtime = load({})
        answer = {"status": "ready"}
    else:
        stage("inference")
        answer = {"status": "passed", "outputs": runtime.predict(req["inputs"])}
    answer["metadata"] = {"team_rules": runtime.rule_report()}
    stage("complete")
    print(json.dumps(answer), flush=True)
"""
    )
    interpreter.chmod(0o700)
    if native_session:
        interpreter.write_text(
            f"#!{sys.executable}\n"
            + _RUNTIME
            + """
# Mirror tools/u1_cli_worker.py: the model process strips PYTHONPATH and
# its interpreter does not have to contain an installed copy of the CLI.
sys.path.insert(0, str(Path(sys.argv[1]).resolve().parents[1] / "src"))
from guardrail_tuner.resources import module

class Adapter:
    requested = ("u1",)

    def __init__(self):
        self.runtime = load({})
        private = Path(os.environ["GT_ONNX_STAGING"]) / "gt-onnx-fixture"
        private.mkdir()
        (private / "model.onnx").write_bytes(b"private")
        record("staged", directory=str(private))
        self.metadata = {"team_rules": self.runtime.rule_report()}

    def set_graph_policy(self, policy):
        self.graph_policy = policy
        if os.environ["GT_PROCESS_MODE"] == "load_failure_slow_close":
            raise NotImplementedError("private load detail")
        if os.environ["GT_PROCESS_MODE"] == "load_slow_close_error":
            time.sleep(7)

    def index(self, value):
        return {"total_tokens": len(value)}

    def prepare_batch_backend(self, batches):
        record("prepare")
        if os.environ["GT_PROCESS_MODE"] == "preparation_hang":
            hang()

    def prove_batch_backend(self, batch):
        record("proof")

    def verify_batch(self, batch, indices):
        return [{"label": item["label"]} for item in self.runtime.predict(batch)]

    def close(self):
        self.runtime.close()
        if os.environ["GT_PROCESS_MODE"] in ("child_close_error", "load_slow_close_error"):
            raise RuntimeError("private child cleanup detail")

if os.environ["GT_PROCESS_MODE"] != "child_ignores_term":
    def interrupted(*_):
        raise KeyboardInterrupt

    original_load = load
    def load(config):
        value = original_load(config)
        signal.signal(signal.SIGTERM, interrupted)
        return value

module("v4_adapters").load_adapter = lambda *args: Adapter()
module("v4_evidence").configure_gpu = lambda *args: None
module("v4_evidence").check_requested_lock = lambda *args: None

def diagnostic(typ, error, tb):
    module("cli_events").failure(error, stderr=True)

sys.excepthook = diagnostic
config = json.loads(Path(sys.argv[sys.argv.index("--config") + 1]).read_text())
if os.environ["GT_PROCESS_MODE"] in ("load_early_eof", "load_open_stderr"):
    sys.stdin.readline()
    record("load")
    os.close(1)
    time.sleep(0.2)
    if os.environ["GT_PROCESS_MODE"] == "load_open_stderr":
        diagnostic(None, NotImplementedError("private startup detail"), None)
        time.sleep(5)
        sys.exit(1)
    raise NotImplementedError("private startup detail")
module("cli_integration").infer_session(config, sys.stdin, sys.stdout, root)
"""
        )
    preset = Path(__file__).resolve().parents[1] / "configs/v4/koala.json"
    return {
        "version": 2,
        "batch_size": 1,
        "environment": str(fixture),
        "timeout_seconds": 36000,
        "variant": json.loads(preset.read_text())["baseline"],
    }


class Server:
    def __init__(self, process, port, root):
        self.process = process
        self.port = port
        self.root = root

    def events(self):
        path = self.root / "events.jsonl"
        if not path.exists():
            return []
        # Ignore a last record while the child is still writing it.
        return [
            json.loads(line)
            for line in path.read_text().splitlines(keepends=True)
            if line.endswith("\n")
        ]

    def diagnostics(self):
        return [
            json.loads(line.removeprefix("U1_DIAGNOSTIC "))
            for line in (self.root.parent / "serve.log").read_text().splitlines(keepends=True)
            if line.startswith("U1_DIAGNOSTIC ") and line.endswith("\n")
        ]

    def wait_diagnostic(self, scope):
        self.wait_for(lambda: any(r.get("scope") == scope for r in self.diagnostics()))
        return next(r for r in self.diagnostics() if r.get("scope") == scope)

    def request(self, path, inputs=None, timeout=12):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            if path in ("/v1/chat/completions", "/v1/completions", "/classify"):
                body = json.dumps(inputs)
            else:
                body = json.dumps({"inputs": inputs}) if inputs is not None else None
            connection.request(
                "POST" if inputs is not None else "GET",
                path,
                body,
                {"Content-Type": "application/json"} if body is not None else {},
            )
            response = connection.getresponse()
            return response.status, response.read().decode()
        finally:
            connection.close()

    def wait_for(self, predicate, seconds=10):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if predicate():
                return
            if self.process.poll() is not None:
                pytest.fail(f"serve exited early ({self.process.returncode})")
            time.sleep(0.02)
        pytest.fail("timed out waiting for serve fixture")

    def wait_event(self, kind):
        self.wait_for(lambda: any(event["kind"] == kind for event in self.events()))

    def ready(self):
        try:
            return self.request("/readyz", timeout=0.3)[0] == 200
        except (OSError, http.client.HTTPException):
            return False

    def wait_failed_exit(self, deadline):
        remaining = deadline - time.monotonic()
        assert remaining > 0, "fatal shutdown exceeded its external deadline"
        try:
            code = self.process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            pytest.fail("serve did not exit within the fatal shutdown bound")
        assert code != 0, "server failure must produce a nonzero CLI exit"

    def assert_single_load(self):
        loads = [event for event in self.events() if event["kind"] == "load"]
        assert len(loads) == 1, "serve must never reload or retry the model"
        assert loads[0]["pid"] != self.process.pid, "model loaded in the HTTP process"

    def assert_children_stopped(self, deadline):
        pids = {event["pid"] for event in self.events() if event["kind"] in ("load", "descendant")}
        while time.monotonic() < deadline:
            if not any(_running(pid) for pid in pids) and time.monotonic() <= deadline:
                return
            time.sleep(0.02)
        pytest.fail("inference process or TERM-ignoring descendant survived server exit")


def _running(pid):
    # A reparented zombie is terminated, even if init has not reaped it yet.
    result = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)],
        capture_output=True,
        text=True,
        timeout=2,
    )
    return bool(result.stdout.strip()) and not result.stdout.lstrip().startswith("Z")


@contextmanager
def _full_pipe():
    # Keep the read end open but unread until the CLI has exited. Unlike a
    # selective mock this blocks Uvicorn and Python's normal stderr too.
    reader, writer = os.pipe()
    try:
        os.set_blocking(writer, False)
        for chunk in (b"x" * 4096, b"x"):
            try:
                while True:
                    os.write(writer, chunk)
            except BlockingIOError:
                pass
        os.set_blocking(writer, True)
        yield writer
    finally:
        os.close(writer)
        os.close(reader)


@contextmanager
def _serve(
    tmp_path,
    *,
    http_timeout=8,
    inference_timeout=2,
    load_timeout=5,
    mode="normal",
    warmup=None,
    native_session=False,
    stderr=None,
):
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "sitecustomize.py").write_text(_SITECUSTOMIZE)
    config = tmp_path / "plan.json"
    config.write_text(json.dumps({"execution": _v2_config(fixture, native_session=native_session)}))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    source = Path(__file__).resolve().parents[1] / "src"
    env = {
        **os.environ,
        "GT_PROCESS_FIXTURE": str(fixture),
        "GT_PROCESS_MODE": mode,
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "PYTHONPATH": os.pathsep.join(
            (str(fixture), str(source), os.environ.get("PYTHONPATH", ""))
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "U1_CLI_PROGRESS": "0",
    }
    env.pop("U1_CLI_EVENTS_FILE", None)
    command = [
        sys.executable,
        "-m",
        "guardrail_tuner",
        "serve",
        "--config",
        str(config),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--queue-size",
        "2",
        "--timeout",
        str(http_timeout),
        "--inference-timeout",
        str(inference_timeout),
        "--load-timeout",
        str(load_timeout),
    ]
    if warmup is not None:
        command.extend(("--warmup-text", warmup))
    with (tmp_path / "serve.log").open("wb") as log:
        process = subprocess.Popen(
            command,
            cwd=tmp_path,
            env=env,
            stdout=log,
            stderr=log if stderr is None else stderr,
            start_new_session=True,
        )
        server = Server(process, port, fixture)
        try:
            yield server
        finally:
            # Workers can create a separate session, so clean their recorded groups too.
            groups = {process.pid} | {event["pgid"] for event in server.events()}
            for group in groups - {os.getpgrp()}:
                try:
                    os.killpg(group, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait(timeout=5)


@pytest.mark.parametrize(
    "mode,text,timeout,stall_timeout,code,error_type",
    [
        ("normal", "first", 10, 10, None, None),
        ("child_close_error", "first", 10, 10, "runtime_failure", "RuntimeError"),
        ("child_close_error", "fail", 10, 10, "unsupported_backend", "NotImplementedError"),
        ("child_close_error", "slow", 1, 10, "timeout", "UnknownError"),
        ("child_close_error", "slow", 10, 1, "stall_timeout", "StallTimeout"),
        ("child_slow_close", "first", 10, 10, None, None),
        ("child_slow_close", "fail", 10, 10, "unsupported_backend", "NotImplementedError"),
        ("child_slow_close", "slow", 1, 10, "timeout", "UnknownError"),
        ("child_ignores_term", "first", 10, 10, "runtime_failure", "RuntimeError"),
        ("load_slow_close_error", "first", 1, 10, "timeout", "UnknownError"),
    ],
)
def test_run_checks_child_close_and_preserves_primary_failure(
    tmp_path, mode, text, timeout, stall_timeout, code, error_type
):
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    execution = _v2_config(fixture, native_session=True)
    execution["timeout_seconds"] = timeout
    config = tmp_path / "plan.json"
    config.write_text(json.dumps({"execution": execution}))
    env = {
        **os.environ,
        "GT_PROCESS_FIXTURE": str(fixture),
        "GT_PROCESS_MODE": mode,
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "CUDA_VISIBLE_DEVICES": "",
    }
    env.pop("U1_CLI_EVENTS_FILE", None)
    command = [
        sys.executable,
        "-m",
        "guardrail_tuner",
        "run",
        "--config",
        str(config),
        "--text",
        text,
        "--stall-timeout",
        str(stall_timeout),
        "--quiet",
    ]
    with subprocess.Popen(
        command,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as process:
        observer = Server(process, 0, fixture)
        try:
            stdout, stderr = process.communicate(timeout=15)
            assert process.returncode == (1 if code else 0)
            result = json.loads(stdout)
            if code:
                assert result["status"] == "failed"
                assert result["code"] == code
                assert result["error_type"] == error_type
                if code == "timeout":
                    assert result["phase"] == (
                        "load" if mode == "load_slow_close_error" else "inference"
                    )
                diagnostic = Path(result["diagnostic_path"]).read_text()
                assert "private child cleanup detail" not in diagnostic
                assert "private inference detail" not in diagnostic
                if text == "first" and code == "runtime_failure":
                    stored = json.loads(diagnostic)
                    assert result["phase"] == stored["phase"] == "shutdown"
                    assert type(result["returncode"]) is int
                    assert result["returncode"] == stored["returncode"]
                    assert result["returncode"] == (
                        1 if mode == "child_close_error" else -signal.SIGKILL
                    )
            else:
                assert result["outputs"] == [{"label": "OK"}]
            assert "private child cleanup detail" not in stdout + stderr
            assert "private inference detail" not in stdout + stderr
            events = observer.events()
            assert [e["inputs"] for e in events if e["kind"] == "predict"] == (
                [] if mode == "load_slow_close_error" else [[text]]
            )
            assert sum(e["kind"] == "load" for e in events) == 1
            assert sum(e["kind"] == "close" for e in events) == 1
            if mode == "child_slow_close":
                # A valid failure response also allows cleanup; a timeout does not.
                expected_cleanups = 0 if code == "timeout" else 1
                assert sum(e["kind"] == "cleanup_done" for e in events) == expected_cleanups
            for event in events:
                if event["kind"] == "staged":
                    assert not Path(event["directory"]).exists()
            observer.assert_children_stopped(time.monotonic() + 3)
        finally:
            groups = {process.pid} | {event["pgid"] for event in observer.events()}
            for group in groups - {os.getpgrp()}:
                try:
                    os.killpg(group, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait(timeout=5)


@pytest.mark.parametrize("mode", ["normal", "no_threads"])
def test_serve_single_load_success_then_fatal_hang_cleans_descendants(tmp_path, mode):
    with _serve(tmp_path, warmup="warmup", mode=mode) as server:
        server.wait_for(server.ready)
        assert json.loads(server.request("/readyz")[1])["rules"]["applied"] == ["c8"]
        assert server.request("/livez")[0] == 200
        for text in ("first", "second"):
            status, body = server.request("/infer", [text])
            assert status == 200
            assert json.loads(body) == {"outputs": [{"label": "OK", "logits": [1.0, 0.0]}]}
        server.assert_single_load()
        with ThreadPoolExecutor(max_workers=2) as clients:
            active = clients.submit(server.request, "/infer", ["hang"])
            server.wait_event("descendant")
            if mode == "no_threads":
                (server.root / "exhausted").touch()
            dispatched = next(
                event["at"]
                for event in server.events()
                if event["kind"] == "predict" and event["inputs"] == ["hang"]
            )
            queued = clients.submit(server.request, "/infer", ["queued"])
            server.wait_for(
                lambda: (
                    "guardrail_inference_queue_depth 1"
                    in server.request("/metrics", timeout=0.3)[1]
                ),
                seconds=1,
            )
            assert active.result(timeout=10)[0] == 504
            assert queued.result(timeout=10)[0] == 503
        for path, field in (("/readyz", "ready"), ("/livez", "live")):
            try:
                status, body = server.request(path, timeout=0.3)
            except (OSError, http.client.HTTPException):
                continue  # The listener may already have stopped after sending the errors.
            assert status == 503
            assert json.loads(body)[field] is False
        deadline = dispatched + 2 + 10
        server.wait_failed_exit(deadline)
        assert "Inference deadline exceeded" in (tmp_path / "serve.log").read_text()
        # HTTP has an eight-second budget; the worker's two-second expiry is not HTTP expiry.
        assert [record["scope"] for record in server.diagnostics()] == ["worker"]
        server.assert_single_load()
        assert [event["inputs"] for event in server.events() if event["kind"] == "predict"] == [
            ["warmup"],
            ["first"],
            ["second"],
            ["hang"],
        ]
        server.assert_children_stopped(deadline)


@pytest.mark.parametrize("full_pipe", [False, True])
def test_stalled_diagnostic_sink_preserves_responses_exit_and_cleanup(tmp_path, full_pipe):
    from contextlib import nullcontext

    with (
        _full_pipe() if full_pipe else nullcontext() as stderr,
        _serve(
            tmp_path,
            mode="normal" if full_pipe else "blocked_diagnostics",
            native_session=True,
            stderr=stderr,
        ) as server,
    ):
        server.wait_for(server.ready)
        with ThreadPoolExecutor(max_workers=2) as clients:
            active = clients.submit(server.request, "/infer", ["hang"])
            server.wait_event("descendant")
            dispatched = next(e["at"] for e in server.events() if e["kind"] == "predict")
            queued = clients.submit(server.request, "/infer", ["must not execute"])
            server.wait_for(
                lambda: "guardrail_inference_queue_depth 1" in server.request("/metrics")[1],
                seconds=1,
            )
            assert active.result(timeout=5)[0] == 504
            assert queued.result(timeout=5)[0] == 503
        deadline = dispatched + 2 + 10
        server.wait_failed_exit(deadline)
        assert server.process.returncode == 1
        if not full_pipe:
            blocked = [e for e in server.events() if e["kind"] == "diagnostic_blocked"]
            assert len(blocked) == 1 and blocked[0]["pid"] == server.process.pid
        term = next(e["at"] for e in server.events() if e["kind"] == "term")
        assert 1.8 <= term - dispatched < 3
        assert [e["inputs"] for e in server.events() if e["kind"] == "predict"] == [["hang"]]
        staged = next(e for e in server.events() if e["kind"] == "staged")
        assert not Path(staged["directory"]).exists()
        server.assert_single_load()
        server.assert_children_stopped(deadline)


@pytest.mark.parametrize("path", ["/infer", "/v1/chat/completions"])
def test_native_slow_upload_never_dispatches_and_worker_recovers(tmp_path, path):
    with _serve(tmp_path, http_timeout=0.75) as server:
        server.wait_for(server.ready)
        model = json.loads(server.request("/v1/models")[1])["data"][0]["id"]
        with socket.create_connection(("127.0.0.1", server.port), timeout=4) as upload:
            upload.sendall(
                f"POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 50\r\n\r\n{{".encode()
            )
            with upload.makefile("rb") as response:
                assert response.readline().startswith(b"HTTP/1.1 504 ")
        assert not any(e["kind"] == "predict" for e in server.events())
        messages = [{"role": "user", "content": "hello"}]
        payload = {"model": model, "messages": messages} if path != "/infer" else [messages]
        assert server.request(path, payload)[0] == 200
        server.assert_single_load()
        assert [e["inputs"] for e in server.events() if e["kind"] == "predict"] == [[messages]]


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions", "/classify"])
def test_api_timeout_drains_shared_infer_queue_and_reaps_worker(tmp_path, path):
    with _serve(tmp_path) as server:
        server.wait_for(server.ready)
        model = json.loads(server.request("/v1/models")[1])["data"][0]["id"]
        body = {
            "/v1/chat/completions": {
                "model": model,
                "messages": [{"role": "user", "content": "hang"}],
            },
            "/v1/completions": {"model": model, "prompt": "hang"},
            "/classify": {"input": "hang"},
        }[path]
        with ThreadPoolExecutor(max_workers=2) as clients:
            active = clients.submit(server.request, path, body)
            server.wait_event("descendant")
            dispatched = next(e["at"] for e in server.events() if e["kind"] == "predict")
            queued = clients.submit(server.request, "/infer", ["queued"])
            server.wait_for(
                lambda: "guardrail_inference_queue_depth 1" in server.request("/metrics")[1],
                seconds=1,
            )
            status, result = active.result(timeout=5)
            assert status == 504 and json.loads(result)["error"]["code"] == "timeout"
            assert queued.result(timeout=5)[0] == 503
        server.wait_failed_exit(dispatched + 2 + 10)
        server.assert_children_stopped(dispatched + 2 + 10)
        server.assert_single_load()
        assert sum(e["kind"] == "predict" for e in server.events()) == 1


def test_idle_worker_exit_is_visible_on_probes(tmp_path):
    with _serve(tmp_path, mode="idle_child") as server:
        server.wait_for(server.ready)
        server.wait_event("descendant")
        loaded = next(event for event in server.events() if event["kind"] == "load")
        descendant = next(event for event in server.events() if event["kind"] == "descendant")
        assert _running(descendant["pid"])
        os.kill(loaded["pid"], signal.SIGKILL)
        # No probe or supervisor intervention should be needed to reap the group.
        server.wait_for(lambda: not _running(descendant["pid"]), seconds=5)
        assert server.request("/livez")[0] == 503
        assert server.request("/readyz")[0] == 503
        assert server.request("/infer", ["should not run"])[0] == 503
        server.assert_single_load()
        deadline = time.monotonic() + 10
        server.process.terminate()
        server.process.wait(timeout=10)
        server.assert_children_stopped(deadline)


def test_sigint_detects_worker_exit_before_next_health_poll(tmp_path):
    with _serve(tmp_path) as server:
        server.wait_for(server.ready)
        pid = next(event["pid"] for event in server.events() if event["kind"] == "load")
        # Pause only the HTTP process so it cannot observe the crash before SIGINT.
        server.process.send_signal(signal.SIGSTOP)
        try:
            os.kill(pid, signal.SIGKILL)
            server.wait_for(lambda: not _running(pid), seconds=3)
            server.process.send_signal(signal.SIGINT)
        finally:
            server.process.send_signal(signal.SIGCONT)
        deadline = time.monotonic() + 10
        server.wait_failed_exit(deadline)
        assert "Inference worker failed" in (tmp_path / "serve.log").read_text()
        server.assert_children_stopped(deadline)


def test_sigterm_drains_only_dispatched_request(tmp_path):
    with _serve(tmp_path, http_timeout=30, inference_timeout=30) as server:
        server.wait_for(server.ready)
        with ThreadPoolExecutor(max_workers=2) as clients:
            active = clients.submit(server.request, "/infer", ["slow"])
            server.wait_event("predict")
            queued = clients.submit(server.request, "/infer", ["queued"])
            server.wait_for(
                lambda: "guardrail_inference_queue_depth 1" in server.request("/metrics")[1]
            )
            deadline = time.monotonic() + 12
            server.process.terminate()
            assert queued.result(timeout=3)[0] == 503
            assert active.result(timeout=10)[0] == 200
        server.process.wait(timeout=deadline - time.monotonic())
        server.assert_children_stopped(deadline)
        assert [e["inputs"] for e in server.events() if e["kind"] == "predict"] == [["slow"]]


def test_sigint_after_inference_exits_cleanly(tmp_path):
    with _serve(tmp_path) as server:
        server.wait_for(server.ready)
        assert server.request("/infer", ["first"])[0] == 200
        deadline = time.monotonic() + 10
        os.killpg(server.process.pid, signal.SIGINT)
        code = server.process.wait(timeout=10)
        server.assert_children_stopped(deadline)
        log = (tmp_path / "serve.log").read_text()
        assert code == 0, log
        assert '"status": "failed"' not in log
        assert "Traceback" not in log


@pytest.mark.parametrize(
    "mode,error",
    [
        ("runner_close_error", "OSError"),
        ("runtime_close_error", "RuntimeError"),
        ("both_close_errors", "OSError"),
        ("unconfirmed_stop", "WorkerDeadlineExceeded"),
    ],
)
def test_sigint_after_http_success_reports_cleanup_failure(tmp_path, mode, error):
    with _serve(tmp_path, mode=mode) as server:
        server.wait_for(server.ready)
        assert server.request("/infer", ["first"])[0] == 200
        deadline = time.monotonic() + 10
        server.process.send_signal(signal.SIGINT)
        server.wait_failed_exit(deadline)
        assert server.process.returncode == 1
        server.assert_children_stopped(deadline)
        assert any(event["kind"] == "runtime_close" for event in server.events())
        log = (tmp_path / "serve.log").read_text()
        assert f"Worker shutdown failed: {error}" in log
        assert "Future exception was never retrieved" not in log
        assert "Exception in thread" not in log


def test_sigint_waits_for_slow_adapter_cleanup_after_http_200(tmp_path):
    with _serve(tmp_path, mode="child_slow_close", native_session=True) as server:
        server.wait_for(server.ready)
        assert server.request("/infer", ["first"])[0] == 200
        deadline = time.monotonic() + 10
        server.process.send_signal(signal.SIGINT)
        assert server.process.wait(timeout=10) == 0
        server.assert_children_stopped(deadline)
        assert sum(e["kind"] == "cleanup_done" for e in server.events()) == 1
        assert "Worker shutdown failed" not in (tmp_path / "serve.log").read_text()


@pytest.mark.parametrize("mode", ["child_close_error", "child_ignores_term"])
def test_sigint_detects_failed_adapter_close_in_child_after_http_200(tmp_path, mode):
    with _serve(tmp_path, mode=mode, native_session=True) as server:
        server.wait_for(server.ready)
        assert server.request("/infer", ["first"])[0] == 200
        deadline = time.monotonic() + 10
        server.process.send_signal(signal.SIGINT)
        server.wait_failed_exit(deadline)
        assert server.process.returncode == 1
        server.assert_children_stopped(deadline)
        assert any(e["kind"] == "close" for e in server.events())
        assert "Worker shutdown failed: RuntimeError" in (tmp_path / "serve.log").read_text()


def test_second_sigint_during_child_cleanup_explicitly_accepts_sigkill(tmp_path):
    with _serve(tmp_path, mode="child_slow_close", native_session=True) as server:
        server.wait_for(server.ready)
        assert server.request("/infer", ["first"])[0] == 200
        deadline = time.monotonic() + 10
        server.process.send_signal(signal.SIGINT)
        server.wait_event("close")
        assert server.process.poll() is None
        server.process.send_signal(signal.SIGINT)
        assert server.process.wait(timeout=deadline - time.monotonic()) == 0
        server.assert_children_stopped(deadline)
        assert not any(e["kind"] == "cleanup_done" for e in server.events())
        assert "Worker shutdown failed" not in (tmp_path / "serve.log").read_text()


def test_inference_deadline_survives_simultaneous_cleanup_failures(tmp_path):
    with _serve(tmp_path, mode="both_close_errors") as server:
        server.wait_for(server.ready)
        assert server.request("/infer", ["hang"])[0] == 504
        deadline = time.monotonic() + 10
        server.wait_failed_exit(deadline)
        server.assert_children_stopped(deadline)
        assert any(event["kind"] == "runtime_close" for event in server.events())
        log = (tmp_path / "serve.log").read_text()
        assert "guardrail-tuner: Inference deadline exceeded" in log
        assert "Worker shutdown failed" not in log
        assert "Future exception was never retrieved" not in log
        assert "Exception in thread" not in log


def test_second_interrupt_ends_drain_and_reaps_hung_worker(tmp_path):
    with _serve(tmp_path, http_timeout=60, inference_timeout=60) as server:
        server.wait_for(server.ready)
        with ThreadPoolExecutor(max_workers=2) as clients:
            active = clients.submit(server.request, "/infer", ["hang"])
            server.wait_event("descendant")
            queued = clients.submit(server.request, "/infer", ["queued"])
            server.wait_for(
                lambda: "guardrail_inference_queue_depth 1" in server.request("/metrics")[1]
            )
            server.process.send_signal(signal.SIGINT)
            assert queued.result(timeout=3)[0] == 503
            # Let Uvicorn enter shutdown after its next 100 ms main-loop tick.
            time.sleep(0.3)
            assert not active.done()
            deadline = time.monotonic() + 10
            server.process.send_signal(signal.SIGINT)
            assert active.result(timeout=3)[0] == 503
        assert server.process.wait(timeout=deadline - time.monotonic()) == 0
        server.assert_children_stopped(deadline)


@pytest.mark.parametrize("shutdown_signal", [None, signal.SIGTERM, signal.SIGINT])
def test_shutdown_rejects_unfinished_upload_and_preserves_fatal_deadline(tmp_path, shutdown_signal):
    with _serve(tmp_path, http_timeout=60, inference_timeout=2) as server:
        server.wait_for(server.ready)
        with socket.create_connection(("127.0.0.1", server.port), timeout=10) as upload:
            upload.sendall(
                b"POST /infer HTTP/1.1\r\nHost: localhost\r\nContent-Length: 50\r\n"
                b"Expect: 100-continue\r\n\r\n"
            )
            with upload.makefile("rb") as response, ThreadPoolExecutor(1) as clients:
                assert response.readline().startswith(b"HTTP/1.1 100 ")
                assert response.readline() == b"\r\n"
                active = clients.submit(server.request, "/infer", ["hang"])
                server.wait_event("descendant")
                dispatched = next(e["at"] for e in server.events() if e["kind"] == "predict")
                if shutdown_signal is not None:
                    server.process.send_signal(shutdown_signal)
                assert response.readline().startswith(b"HTTP/1.1 503 ")
                assert active.result(timeout=5)[0] == 504
        deadline = dispatched + 2 + 10
        server.wait_failed_exit(deadline)
        server.assert_children_stopped(deadline)
        if shutdown_signal == signal.SIGINT:
            assert "Inference deadline exceeded" in (tmp_path / "serve.log").read_text()
        assert any(event["kind"] == "term" for event in server.events())


@pytest.mark.parametrize("disconnect", [False, True])
def test_serve_http_expiry_does_not_cancel_independent_inference_deadline(tmp_path, disconnect):
    with _serve(tmp_path, http_timeout=1.5, inference_timeout=3) as server:
        server.wait_for(server.ready)
        if disconnect:
            connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=2)
            try:
                connection.request("POST", "/infer", json.dumps({"inputs": ["hang"]}))
                server.wait_event("descendant")
            finally:
                connection.close()
        else:
            status, _ = server.request("/infer", ["hang"])
            assert status == 504
            report = server.wait_diagnostic("http")
            assert report["phase"] == "worker"
            assert report["worker"]["phase"] == "inference"
            assert report["worker"]["operation"] == 2
        server.wait_event("descendant")
        dispatched = next(event["at"] for event in server.events() if event["kind"] == "predict")
        assert time.monotonic() < dispatched + 3
        assert server.process.poll() is None
        assert server.request("/readyz")[0] == 200
        assert server.request("/livez")[0] == 200
        deadline = dispatched + 3 + 10
        server.wait_failed_exit(deadline)
        report = next(r for r in server.diagnostics() if r.get("scope") == "worker")
        assert report["phase"] == "worker"
        assert report["worker"]["phase"] == "inference"
        if not disconnect:
            http_report = next(r for r in server.diagnostics() if r.get("scope") == "http")
            assert report["operation"] == http_report["operation"]
            assert report["elapsed_seconds"] > http_report["elapsed_seconds"]
        # The first TERM marks timeout detection, independent of the shutdown grace.
        term = next(event["at"] for event in server.events() if event["kind"] == "term")
        assert 2.8 <= term - dispatched < 4
        server.assert_single_load()
        server.assert_children_stopped(deadline)


@pytest.mark.parametrize("phase", ["preparation", "inference"])
def test_real_session_reports_hung_stage_then_drains_queue_without_progress(tmp_path, phase):
    mode = "preparation_hang" if phase == "preparation" else "normal"
    with _serve(
        tmp_path, native_session=True, mode=mode, http_timeout=1.5, inference_timeout=3
    ) as server:
        server.wait_for(server.ready)
        status, _ = server.request("/infer", ["hang"])
        assert status == 504
        http_report = server.wait_diagnostic("http")
        assert http_report["phase"] == "worker"
        assert http_report["worker"]["phase"] == phase
        assert server.process.poll() is None
        # Enqueue late enough that the fatal worker limit precedes this HTTP limit.
        time.sleep(0.5)
        assert server.request("/infer", ["must not execute"])[0] == 503
        server.wait_failed_exit(time.monotonic() + 10)
        fatal = next(r for r in server.diagnostics() if r.get("scope") == "worker")
        assert fatal["operation"] == http_report["operation"]
        assert fatal["worker"]["operation"] == http_report["worker"]["operation"] == 2
        assert fatal["worker"]["phase"] == phase
        assert fatal["elapsed_seconds"] > http_report["elapsed_seconds"]
        assert "validation" in fatal["worker"]["durations_seconds"]
        assert "hang" not in json.dumps(server.diagnostics())
        staged = next(e for e in server.events() if e["kind"] == "staged")
        assert not Path(staged["directory"]).exists()
        assert not any(
            event["kind"] == "predict" and event["inputs"] == ["must not execute"]
            for event in server.events()
        )
        server.assert_single_load()
        server.assert_children_stopped(time.monotonic() + 2)


@pytest.mark.parametrize("mode", ["load_early_eof", "load_open_stderr"])
def test_load_eof_preserves_delayed_worker_diagnostic(tmp_path, mode):
    with _serve(tmp_path, mode=mode, native_session=True, load_timeout=1) as server:
        deadline = time.monotonic() + 8
        server.wait_failed_exit(deadline)
        server.assert_single_load()
        server.assert_children_stopped(deadline)
        assert [r.get("code") for r in server.diagnostics()] == ["unsupported_backend"]
        assert "private startup detail" not in (tmp_path / "serve.log").read_text()


def test_failed_load_reports_original_error_before_slow_cleanup(tmp_path):
    with _serve(
        tmp_path, mode="load_failure_slow_close", native_session=True, load_timeout=2
    ) as server:
        deadline = time.monotonic() + 10
        server.wait_failed_exit(deadline)
        server.assert_single_load()
        server.assert_children_stopped(deadline)
        assert [r.get("code") for r in server.diagnostics()] == ["unsupported_backend"]
        assert "private load detail" not in (tmp_path / "serve.log").read_text()
        events = server.events()
        assert sum(e["kind"] == "cleanup_done" for e in events) == 1
        staged = next(e for e in events if e["kind"] == "staged")
        assert not Path(staged["directory"]).exists()


def test_startup_timeout_exits_with_undrained_stderr(tmp_path):
    with (
        _full_pipe() as stderr,
        _serve(tmp_path, mode="load_hang", load_timeout=2, stderr=stderr) as server,
    ):
        server.wait_event("descendant")
        deadline = next(e["at"] for e in server.events() if e["kind"] == "load") + 2 + 10
        server.wait_failed_exit(deadline)
        # Newer Uvicorn exits directly with STARTUP_FAILURE; older versions
        # return to serve_http, which reports the failure through the CLI.
        assert server.process.returncode in (1, 3)
        server.assert_children_stopped(deadline)


@pytest.mark.parametrize("mode,warmup", [("load_hang", None), ("normal", "hang")])
def test_serve_startup_deadline_includes_loading_and_warmup(tmp_path, mode, warmup):
    with _serve(tmp_path, mode=mode, warmup=warmup, load_timeout=2, inference_timeout=30) as server:
        server.wait_event("descendant")
        loaded = next(event["at"] for event in server.events() if event["kind"] == "load")
        assert not server.ready()
        deadline = loaded + 2 + 10
        server.wait_failed_exit(deadline)
        report = next(r for r in server.diagnostics() if r.get("scope") == "startup")
        assert report["phase"] == ("load" if mode == "load_hang" else "warmup")
        assert report["worker"]["phase"] == ("load" if mode == "load_hang" else "inference")
        assert "hang" not in json.dumps(report)
        server.assert_single_load()
        server.assert_children_stopped(deadline)
        predictions = [event["inputs"] for event in server.events() if event["kind"] == "predict"]
        assert predictions == ([] if mode == "load_hang" else [["hang"]])


@pytest.mark.parametrize("shutdown_signal", [signal.SIGTERM, signal.SIGINT])
@pytest.mark.parametrize("mode,warmup", [("load_hang", None), ("normal", "hang")])
def test_signal_interrupts_startup(tmp_path, mode, warmup, shutdown_signal):
    with _serve(tmp_path, mode=mode, warmup=warmup, load_timeout=600) as server:
        server.wait_event("descendant")
        assert not server.ready()
        deadline = time.monotonic() + 10
        server.process.send_signal(shutdown_signal)
        server.wait_failed_exit(deadline)
        server.assert_single_load()
        server.assert_children_stopped(deadline)


@pytest.mark.parametrize("runner_error", [None, OSError("runner close")])
@pytest.mark.parametrize("runtime_error", [None, RuntimeError("runtime close")])
def test_worker_stop_returns_first_error_and_always_closes_runtime(runner_error, runtime_error):
    from guardrail_tuner.serve_process import WorkerControl

    async def exercise():
        control = WorkerControl()
        runner = SimpleNamespace(close=Mock(side_effect=runner_error))
        runtime = SimpleNamespace(close=Mock(side_effect=runtime_error))
        control.runner = runner
        deadline = time.monotonic() + 1
        completion = control.stop(runtime, deadline=deadline)
        error = runner_error or runtime_error
        if error is None:
            await completion
        else:
            with pytest.raises(type(error)) as caught:
                await completion
            assert caught.value is error
        runner.close.assert_called_once_with(
            deadline=deadline, force_requested=control.force_requested.is_set
        )
        runtime.close.assert_called_once_with()
        await asyncio.sleep(0)
        repeated = control.stop(runtime, deadline=deadline + 10)
        if error is None:
            await repeated
        else:
            with pytest.raises(type(error)) as caught:
                await repeated
            assert caught.value is error
        runtime.close.assert_called_once_with()

    asyncio.run(exercise())


def test_runner_close_uses_one_deadline_and_rejects_unconfirmed_exit(monkeypatch):
    import queue

    from guardrail_tuner import jsonl_process

    clock = [10.0]
    monkeypatch.setattr(jsonl_process, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    waits = []

    def wait(*, timeout):
        waits.append(timeout)
        clock[0] += timeout
        raise subprocess.TimeoutExpired("fixture", timeout)

    joins = []

    def join(*, timeout):
        joins.append(timeout)
        clock[0] += timeout

    runner = jsonl_process.PersistentJSONLRunner.__new__(jsonl_process.PersistentJSONLRunner)
    runner.closed = False
    runner._response_received = True
    runner.process = SimpleNamespace(
        poll=lambda: None, wait=wait, stdin=Mock(), stdout=None, stderr=None
    )
    runner.thread = SimpleNamespace(ident=1, join=join, is_alive=lambda: False)
    runner.stderr_thread = SimpleNamespace(ident=2, join=join, is_alive=lambda: False)
    runner.requests = queue.Queue()
    runner.diagnostic_sink = None
    runner.on_exit = Mock()
    runner._stop = Mock()
    with pytest.raises(jsonl_process.WorkerDeadlineExceeded, match="not confirmed"):
        runner.close(deadline=10.5)
    assert waits == [0.5, 0]
    assert joins == [0, 0]
    assert clock[0] == 10.5
    assert [call.kwargs for call in runner._stop.call_args_list] == [
        {"force": True},
        {"force": True},
    ]
    runner.on_exit.assert_not_called()


def test_worker_stop_rejects_completion_after_shared_deadline(monkeypatch):
    from guardrail_tuner import serve_process

    clock = [1.0]
    monkeypatch.setattr(serve_process, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    runner = SimpleNamespace(close=Mock())
    runtime = SimpleNamespace(close=Mock(side_effect=lambda: clock.__setitem__(0, 4.0)))

    async def exercise():
        control = serve_process.WorkerControl()
        control.runner = runner
        try:
            with pytest.raises(serve_process.WorkerDeadlineExceeded):
                await control.stop(runtime, deadline=3.0)
            runner.close.assert_called_once_with(
                deadline=3.0, force_requested=control.force_requested.is_set
            )
            runtime.close.assert_called_once_with()
        finally:
            control._thread.join(timeout=1)

    asyncio.run(exercise())


@pytest.mark.parametrize("primary", [None, "Inference deadline exceeded"])
@pytest.mark.parametrize("late_error", [False, True])
def test_shutdown_deadline_preserves_primary_and_consumes_late_errors(
    monkeypatch, primary, late_error
):
    from guardrail_tuner import serving

    release = threading.Event()
    entered = threading.Event()
    runtime = SimpleNamespace(predict=lambda inputs: inputs)

    def close():
        entered.set()
        assert release.wait(5)
        if late_error:
            raise RuntimeError("late close failure")

    runtime.close = close
    monkeypatch.setattr(serving, "SHUTDOWN_GRACE", 0.05)
    app = serving.create_app(lambda control: runtime)

    async def exercise():
        errors = []
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda loop, context: errors.append(context))
        try:
            started = time.monotonic()
            async with app.router.lifespan_context(app):
                app.state.failure = primary
            assert entered.is_set()
            assert time.monotonic() - started < 1
            expected = primary or "Worker shutdown deadline exceeded"
            assert app.state.failure == expected
            assert app.state.shutdown_complete
            release.set()
            completion = asyncio.wrap_future(app.state.control._stopped)
            with pytest.raises((RuntimeError, serving.WorkerDeadlineExceeded)):
                await asyncio.wait_for(asyncio.shield(completion), 1)
            await asyncio.sleep(0)
            assert app.state.failure == expected
            assert not errors
        finally:
            release.set()

    asyncio.run(exercise())


def test_startup_failure_is_not_replaced_by_cleanup_error():
    from guardrail_tuner.serving import create_app

    runner = SimpleNamespace(
        process=SimpleNamespace(poll=lambda: None),
        diagnostics=SimpleNamespace(finish=lambda: None),
        close=Mock(side_effect=OSError("cleanup failed")),
    )

    def load(control):
        control.runner = runner
        raise ValueError("startup failed")

    app = create_app(load)

    async def exercise():
        with pytest.raises(RuntimeError, match="Inference runtime failed to initialize"):
            async with app.router.lifespan_context(app):
                pytest.fail("startup unexpectedly succeeded")
        assert app.state.failure == "Inference runtime failed to initialize"
        assert isinstance(app.state.control._stopped.exception(), OSError)

    asyncio.run(exercise())
