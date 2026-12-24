"""CPU-only checks of bounded, operation-scoped serve timeout evidence."""

import asyncio
import json
import sys
import threading
import time
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guardrail_tuner import jsonl_process, u1_bridge
from guardrail_tuner.jsonl_process import (
    OperationDiagnostics,
    PersistentJSONLRunner,
    WorkerDeadlineExceeded,
)
from u1_benchmark import cli_events, cli_integration


def stage(operation, phase, elapsed, **extra):
    return dict(kind="stage", operation=operation, phase=phase, elapsed_seconds=elapsed, **extra)


def test_snapshot_is_bounded_monotonic_and_rejects_previous_operation(monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(jsonl_process, "time", SimpleNamespace(monotonic=clock))
    diagnostic = OperationDiagnostics(1)
    diagnostic.receive(stage(1, "preparation", 0.1, inputs="PRIVATE"))
    clock.return_value = 11.0
    diagnostic.receive(stage(1, "preflight", 0.6))
    assert diagnostic.snapshot()["durations_seconds"] == {"preparation": 0.5}
    diagnostic.begin(2)
    diagnostic.receive(stage(2, "validation", 0.0))
    diagnostic.receive(stage(1, "inference", 99))
    for invalid in (
        stage(True, "inference", 1),
        stage(2, "PRIVATE/path", 1),
        stage(2, "inference", float("inf")),
        stage(2, "inference", float("nan")),
        stage(2, "inference", -1),
    ):
        diagnostic.receive(invalid)
    assert diagnostic.snapshot()["phase"] == "validation"
    assert diagnostic.snapshot(1) == {"operation": 1, "phase": "unknown"}
    for _ in range(1000):
        diagnostic.receive(stage(2, "preparation", 0.1))
        diagnostic.receive(stage(2, "inference", 0.2))
    clock.return_value = 13.0
    value = diagnostic.snapshot()
    assert value["operation"] == 2
    assert value["phase"] == "inference"
    assert value["elapsed_seconds"] == 2.0
    assert value["since_stage_event_seconds"] == 2.0
    assert len(value["durations_seconds"]) <= len(OperationDiagnostics.PHASES)
    assert "PRIVATE" not in json.dumps(value)


def test_stage_protocol_does_not_depend_on_progress_or_eval_files(monkeypatch, tmp_path, capsys):
    path = tmp_path / "unused.jsonl"
    monkeypatch.setenv("U1_CLI_PROGRESS", "0")
    monkeypatch.setenv(cli_events.EVENT_FILE, str(path))
    cli_events.operation_stage(3, "preparation", time.monotonic())
    record = json.loads(capsys.readouterr().err.removeprefix("U1_DIAGNOSTIC "))
    assert set(record) == {"kind", "phase", "operation", "elapsed_seconds"}
    assert record["phase"] == "preparation" and record["operation"] == 3
    assert record["elapsed_seconds"] >= 0
    assert not path.exists()


def test_runner_timeout_snapshot_ignores_stderr_from_previous_operation():
    script = """
import json, sys, time
first = json.loads(input())
print('{}', flush=True)
current = json.loads(input())
def stage(operation, phase, elapsed):
    print('U1_DIAGNOSTIC ' + json.dumps(dict(kind='stage', phase=phase,
          operation=operation, elapsed_seconds=elapsed)), file=sys.stderr, flush=True)
stage(first['diagnostic_operation'], 'inference', 100)
stage(current['diagnostic_operation'], 'preparation', 0.001)
stage(first['diagnostic_operation'], 'inference', 200)
time.sleep(30)
"""
    with PersistentJSONLRunner(
        [sys.executable, "-c", script],
        2,
        diagnostic_sink=lambda _: None,
        diagnostic_operations=True,
    ) as runner:
        assert runner.run({"operation": "load"}) == {}
        runner.deadline = time.monotonic() + 0.2
        with pytest.raises(WorkerDeadlineExceeded):
            runner.run({"operation": "predict"})
        # Taking evidence does not wait for a stdout response or terminate the child.
        snapshot = runner.diagnostics.snapshot(2)
        assert runner.process.poll() is None
        assert snapshot["phase"] == "preparation"
        assert snapshot["elapsed_seconds"] >= 0.2
        assert snapshot["durations_seconds"] == {}
    assert runner.process.poll() is not None


def test_native_diagnostic_list_does_not_accumulate_request_stages():
    native = u1_bridge.NativeInference.__new__(u1_bridge.NativeInference)
    native.diagnostics = []
    for operation in range(1, 1000):
        native.receive_diagnostic(stage(operation, "inference", 1))
    assert native.diagnostics == []
    for returncode in range(20):
        native.receive_diagnostic(
            dict(kind="error", phase="inference", returncode=returncode, message="PRIVATE")
        )
    assert len(native.diagnostics) == 8
    assert "PRIVATE" not in json.dumps(native.diagnostics)


@pytest.mark.parametrize("single_graph", [False, True])
def test_worker_reports_actual_stage_order_for_changing_lengths(
    monkeypatch, tmp_path, single_graph, capsys
):
    events = []
    calls = []
    emit = cli_events.operation_stage

    def observed(operation, phase, started):
        emit(operation, phase, started)
        events.append((operation, phase))

    def confirmed(phase, method, *args):
        assert events[-1][1] == phase
        calls.append((method, args))
        time.sleep(0.002)

    class Adapter:
        metadata = {}
        requested = ("u1",) if single_graph else ()

        def set_graph_policy(self, policy):
            self.graph_policy = policy

        def index(self, value):
            confirmed("validation", "index", value)
            return {"total_tokens": len(value)}

        def prepare_batch_backend(self, batches):
            confirmed("preparation", "prepare", batches)

        def prove_batch_backend(self, batch):
            confirmed("preflight", "prove", batch)

        def verify_batch(self, batch, indices):
            confirmed("inference", "verify", batch)
            return [{"label": "OK"} for _ in batch]

        def close(self):
            calls.append(("close", ()))

    monkeypatch.setattr(cli_events, "operation_stage", observed)
    monkeypatch.setattr("u1_benchmark.v4_adapters.load_adapter", lambda *args: Adapter())
    monkeypatch.setattr("u1_benchmark.v4_evidence.check_requested_lock", lambda *args: None)
    monkeypatch.setattr("u1_benchmark.v4_evidence.configure_gpu", lambda *args: None)
    requests = [{"operation": "load"}]
    requests += [
        {"operation": "predict", "inputs": inputs}
        for inputs in (["a", "longer"], ["a"], ["longer"])
    ]
    output = StringIO()
    cli_integration.infer_session(
        {
            "variant": {"adapter": "fixture", "preparation": {"limit": 100}},
            "environment": "/fixture",
            "batch_size": 1,
        },
        StringIO("".join(json.dumps(request) + "\n" for request in requests)),
        output,
        tmp_path,
    )
    assert [json.loads(line)["status"] for line in output.getvalue().splitlines()] == [
        "ready",
        "passed",
        "passed",
        "passed",
    ]
    assert [args for method, args in calls if method == "prove"] == [(["a"],), (["longer"],)]
    assert calls[-1][0] == "close"
    if single_graph:
        assert [method for method, _ in calls if method != "index"] == [
            "prepare",
            "prove",
            "verify",
            "prepare",
            "prove",
            "verify",
            "prepare",
            "verify",
            "prepare",
            "verify",
            "close",
        ]
    records = [
        json.loads(line.removeprefix("U1_DIAGNOSTIC "))
        for line in capsys.readouterr().err.splitlines()
    ]
    diagnostic = OperationDiagnostics(2)
    for record in records:
        diagnostic.receive(record)
    durations = diagnostic.snapshot()["durations_seconds"]
    assert durations["preparation"] >= 0.002
    assert durations["preflight"] >= 0.004
    assert durations["inference"] >= 0.004
    assert "longer" not in json.dumps(records)


def test_http_timeout_reports_body_queue_and_unconfirmed_worker(capsys):
    pytest.importorskip("fastapi")
    from httpx import ASGITransport, AsyncClient

    from guardrail_tuner.serving import create_app

    entered = threading.Event()
    release = threading.Event()

    def predict(inputs):
        entered.set()
        assert release.wait(3)
        return inputs

    runtime = Mock(spec=["predict", "close"], predict=Mock(side_effect=predict))
    app = create_app(lambda control: runtime, timeout=0.15, inference_timeout=2)

    async def slow():
        yield b'{"inputs":'
        await asyncio.sleep(3)

    async def exercise():
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            assert (await client.post("/infer", content=slow())).status_code == 504
            active = asyncio.create_task(client.post("/infer", json={"inputs": ["PRIVATE"]}))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                queued = asyncio.create_task(client.post("/infer", json={"inputs": ["PRIVATE"]}))
                assert (await active).status_code == 504
                assert (await queued).status_code == 504
                assert (await client.get("/readyz")).status_code == 200
            finally:
                release.set()

    asyncio.run(exercise())
    records = [
        json.loads(line.removeprefix("U1_DIAGNOSTIC "))
        for line in capsys.readouterr().err.splitlines()
    ]
    assert [record["scope"] for record in records] == ["http"] * 3
    assert [record["phase"] for record in records] == ["http_read", "worker", "queue"]
    assert records[1]["worker"]["phase"] == "unknown"
    assert "worker" not in records[2]
    assert "PRIVATE" not in json.dumps(records)
    runtime.close.assert_called_once()


def test_worker_first_deadline_does_not_report_http_expiry(capsys):
    pytest.importorskip("fastapi")
    from httpx import ASGITransport, AsyncClient

    from guardrail_tuner.serving import create_app

    release = threading.Event()

    def predict(inputs):
        assert release.wait(3)
        return inputs

    runtime = Mock(spec=["predict", "close"], predict=Mock(side_effect=predict))
    app = create_app(lambda control: runtime, timeout=2, inference_timeout=0.1)

    async def exercise():
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            try:
                response = await client.post("/infer", json={"inputs": ["PRIVATE"]})
                assert response.status_code == 504
                assert response.json() == {"error": "Inference deadline exceeded"}
                assert (await client.post("/infer", json={"inputs": ["queued"]})).status_code == 503
            finally:
                release.set()

    asyncio.run(exercise())
    records = [
        json.loads(line.removeprefix("U1_DIAGNOSTIC "))
        for line in capsys.readouterr().err.splitlines()
    ]
    assert [record["scope"] for record in records] == ["worker"]
    assert records[0]["elapsed_seconds"] < 2
    assert "PRIVATE" not in json.dumps(records)
    runtime.close.assert_called_once()
