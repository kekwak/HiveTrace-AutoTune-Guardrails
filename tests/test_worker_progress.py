"""CPU-only worker supervision and in-process HTTP requests."""

import asyncio
import json
import logging
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guardrail_tuner import jsonl_process, progress
from guardrail_tuner.jsonl_process import OperationDiagnostics, PersistentJSONLRunner
from guardrail_tuner.serving import create_app, serve_http


def test_only_fresh_active_worker_events_advance_clock(monkeypatch):
    clock = Mock(return_value=0.0)
    for module in (progress, jsonl_process):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=clock))
    diagnostics = OperationDiagnostics(2, track_worker=True)

    def event(phase, offset, operation=2, **kwargs):
        diagnostics.receive(
            dict(kind="stage", phase=phase, operation=operation, elapsed_seconds=offset, **kwargs)
        )

    with progress.session(10, quiet=True):
        progress.stage("worker_start")
        clock.return_value = 5
        event("inference", 0, completed=1)
        clock.return_value = 9
        event("load", 1, operation=1)
        event("inference", 1, completed=1)
        event("inference", 2)
        event("inference", 3, completed=0)
        event("preflight", 1)
        event("preparation", 3)
        event("inference", 4, completed=True)
        assert progress.remaining_stall() == 6
        assert diagnostics.snapshot()["since_stage_event_seconds"] == 4
        event("inference", 4, completed=2)
        assert progress.remaining_stall() == 10
        clock.return_value = 20
        event("validation", 5)
        with pytest.raises(progress.StallTimeout, match="inference"):
            progress.check_stall()
        diagnostics.finish()
        progress.idle()
        event("complete", 6)
        assert progress.remaining_stall() is None


def runner(script, timeout=3):
    return PersistentJSONLRunner(
        [sys.executable, "-u", "-c", script],
        timeout,
        diagnostic_operations=True,
        diagnostic_sink=lambda _: None,
    )


@pytest.mark.parametrize("ordinary_first", [True, False])
def test_silence_before_first_event_obeys_earliest_limit(ordinary_first, capsys):
    with progress.session(1 if ordinary_first else 0.15, quiet=True):
        progress.stage("worker_start")
        with runner("import time; input(); time.sleep(10)", 0.15 if ordinary_first else 2) as proc:
            if ordinary_first:
                with pytest.raises(ValueError, match="TimeoutExpired"):
                    proc.run({"operation": "load"})
            else:
                with pytest.raises(progress.StallTimeout, match="worker_start"):
                    proc.run({"operation": "load"})
            assert proc.process.poll() is not None
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("ordinary_first", [True, False])
def test_worker_events_extend_only_stall_budget(capsys, ordinary_first):
    script = """
import json, sys, time
request = json.loads(input())
for i, phase in enumerate(['validation', 'preparation', 'preflight', 'inference', 'complete']):
    time.sleep(0.1)
    print('U1_DIAGNOSTIC ' + json.dumps(dict(kind='stage', phase=phase, elapsed_seconds=i,
        operation=request['diagnostic_operation'], private='SECRET')), file=sys.stderr)
print('{}')
"""
    with progress.session(0.35, quiet=False), runner(script, 0.42 if ordinary_first else 3) as proc:
        row = {"operation": "predict", "inputs": ["PRIVATE"]}
        if ordinary_first:
            with pytest.raises(ValueError, match="TimeoutExpired"):
                proc.run(row)
        else:
            assert proc.run(row) == {}
    output = capsys.readouterr()
    assert output.out == ""
    assert "Validating inputs" in output.err
    if not ordinary_first:
        assert "Running inference" in output.err
    assert "PRIVATE" not in output.err and "SECRET" not in output.err


def client(app):
    from httpx import ASGITransport, AsyncClient

    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


def records(stderr):
    return [
        json.loads(line.removeprefix("U1_DIAGNOSTIC "))
        for line in stderr.splitlines()
        if line.startswith("U1_DIAGNOSTIC ")
    ]


def test_body_and_queue_stalls_do_not_affect_active_worker(capsys):
    pytest.importorskip("fastapi")
    entered = threading.Event()
    release = threading.Event()

    def predict(rows):
        if rows == ["PRIVATE"]:
            entered.set()
            for i in range(50):
                progress.stage("inference", i)
                if release.wait(0.04):
                    break
        return rows

    runtime = Mock(spec=["predict"], predict=Mock(side_effect=predict))
    app = create_app(lambda control: runtime, timeout=2, inference_timeout=3)

    async def slow():
        yield b'{"inputs":'
        await asyncio.sleep(3)

    async def advancing():
        for chunk in (b'{"inputs":', b"[", b'"ok"', b"]}"):
            await asyncio.sleep(0.08)
            yield chunk

    async def exercise():
        async with app.router.lifespan_context(app), client(app) as http:
            await asyncio.sleep(0.25)
            assert progress.remaining_stall() is None
            active = asyncio.create_task(http.post("/infer", json={"inputs": ["PRIVATE"]}))
            try:
                assert await asyncio.to_thread(entered.wait, 1)
                queued, body = await asyncio.gather(
                    http.post("/infer", json={"inputs": ["queued"]}),
                    http.post("/infer", content=slow()),
                )
                for result in (queued, body):
                    assert result.status_code == 504
                    assert result.json() == {"error": "Request deadline exceeded"}
                assert (await http.get("/readyz")).status_code == 200
                runtime.predict.assert_called_once()
            finally:
                release.set()
            assert (await active).status_code == 200
            assert progress.remaining_stall() is None
            assert (await http.post("/infer", content=advancing())).status_code == 200

    with progress.session(0.2, quiet=False):
        asyncio.run(exercise())
    stderr = capsys.readouterr().err
    assert "PRIVATE" not in stderr
    assert "Processing request" not in stderr and "Running inference" not in stderr
    reports = records(stderr)
    assert sorted(item["phase"] for item in reports) == ["http_read", "queue"]
    assert all(item["code"] == "stall_timeout" and "worker" not in item for item in reports)


@pytest.mark.parametrize("disconnect", [False, True])
def test_stalled_worker_is_reaped_even_after_client_cancellation(disconnect, capsys):
    pytest.importorskip("fastapi")
    entered = threading.Event()
    proc = runner("import time; input(); time.sleep(10)")

    def load(control):
        control.attach(proc)

        def predict(rows):
            entered.set()
            return proc.run({"operation": "predict", "inputs": rows})

        return SimpleNamespace(predict=predict)

    app = create_app(load, timeout=2, inference_timeout=3)

    async def exercise():
        exited = asyncio.Event()
        app.state.request_exit = exited.set
        async with app.router.lifespan_context(app), client(app) as http:
            task = asyncio.create_task(http.post("/infer", json={"inputs": ["PRIVATE"]}))
            assert await asyncio.to_thread(entered.wait, 1)
            if disconnect:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                response = await task
                assert response.status_code == 504
                assert response.json() == {"error": "Inference deadline exceeded"}
            await asyncio.wait_for(exited.wait(), timeout=1)
            assert (await http.get("/readyz")).status_code == 503

    with proc, progress.session(0.2, quiet=True):
        asyncio.run(exercise())
        assert proc.process.poll() is not None
    output = capsys.readouterr()
    assert not output.out and "PRIVATE" not in output.err
    (report,) = records(output.err)
    assert report["code"] == "stall_timeout" and report["scope"] == "worker"
    assert report["last_stage"] == "request"
    assert report["limit_seconds"] == 0.2


@pytest.mark.parametrize("warmup", [True, False])
def test_startup_stall_supervised_without_attached_runner(warmup, capsys):
    pytest.importorskip("fastapi")
    runtime = Mock(spec=["predict", "close"])
    runtime.predict.side_effect = lambda rows: time.sleep(0.3)

    def load(control):
        if not warmup:
            time.sleep(0.3)
        return runtime

    app = create_app(load, load_timeout=2, warmup_text="PRIVATE" if warmup else None)

    async def exercise():
        with pytest.raises(RuntimeError, match="stall_timeout"):
            async with app.router.lifespan_context(app):
                pytest.fail("stalled startup became ready")

    with progress.session(0.1, quiet=True):
        asyncio.run(exercise())
    output = capsys.readouterr()
    assert "PRIVATE" not in output.err
    (report,) = records(output.err)
    assert report["scope"] == "startup"
    assert report["last_stage"] == ("warmup" if warmup else "worker_start")
    assert report["stalled_seconds"] >= 0.1


@pytest.mark.parametrize("quiet", [False, True])
def test_ready_notice_follows_server_startup_without_binding(monkeypatch, capsys, quiet):
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    notices = []
    notice = progress.notice

    async def startup(server, sockets=None):
        assert not notices
        logging.getLogger("uvicorn.error").info("starting HTTP")
        logging.getLogger("uvicorn.error").warning("startup warning")
        server.started = True

    def run(server):
        async def exercise():
            async with server.config.app.router.lifespan_context(server.config.app):
                await server.startup()

        asyncio.run(exercise())

    def observe(message):
        notices.append(message)
        notice(message)

    monkeypatch.setattr(progress, "notice", observe)
    monkeypatch.setattr(uvicorn.Server, "startup", startup)
    monkeypatch.setattr(uvicorn.Server, "run", run)
    with progress.session(None, quiet=quiet):
        serve_http(lambda control: SimpleNamespace(), 0)
    assert notices == ["HTTP server ready"]
    stderr = capsys.readouterr().err
    assert "startup warning" in stderr
    assert ("starting HTTP" in stderr) is not quiet
    assert ("HTTP server ready" in stderr) is not quiet
