import asyncio
import json
import logging
import os
import signal
import sys
import threading
import time
from unittest.mock import Mock

import pytest

from guardrail_tuner.serving import create_app

pytest.importorskip("fastapi")


def test_server_logging_restores_host_loggers_on_failure():
    from guardrail_tuner.serving import _server_logging

    def snapshot():
        return {
            logger.name: (list(logger.handlers), logger.level, logger.propagate)
            for logger in map(
                logging.getLogger, ("uvicorn", "uvicorn.error", "uvicorn.asgi", "uvicorn.access")
            )
        }

    before = snapshot()
    with pytest.raises(RuntimeError, match="startup failed"), _server_logging():
        assert not logging.getLogger("uvicorn.error").propagate
        assert not logging.getLogger("uvicorn.access").handlers
        raise RuntimeError("startup failed")
    assert snapshot() == before


@pytest.mark.parametrize("blocked_method", ["write", "flush"])
def test_diagnostic_writer_bounds_jobs_and_shutdown_with_stalled_sink(monkeypatch, blocked_method):
    from guardrail_tuner.serving import _DiagnosticWriter

    entered = threading.Event()
    release = threading.Event()

    def blocked(*args):
        entered.set()
        assert release.wait(5)

    stream = Mock()
    getattr(stream, blocked_method).side_effect = blocked
    monkeypatch.setattr(sys, "stderr", stream)
    writer = _DiagnosticWriter()

    async def exercise():
        writer.write("first")
        assert await asyncio.to_thread(entered.wait, 1)
        for _ in range(1000):
            writer.write("queued")
        assert writer._jobs.qsize() == 8
        assert writer._thread.daemon
        started = time.monotonic()
        await asyncio.wait_for(writer.close(), 0.5)
        assert time.monotonic() - started < 0.5
        assert writer._thread.is_alive()
        queued = writer._jobs.qsize()
        writer.write("after shutdown")
        assert writer._jobs.qsize() == queued

    try:
        asyncio.run(exercise())
    finally:
        release.set()
        writer._thread.join(timeout=1)
    assert not writer._thread.is_alive()


def test_diagnostic_writer_thread_exhaustion_is_best_effort(monkeypatch):
    from guardrail_tuner.serving import _DiagnosticWriter

    monkeypatch.setattr(threading.Thread, "start", Mock(side_effect=RuntimeError("no threads")))
    writer = _DiagnosticWriter()
    writer.write("discarded")
    asyncio.run(writer.close())
    assert writer._jobs.empty()


@pytest.mark.parametrize("scope", ["http", "worker", "startup"])
def test_stalled_diagnostic_does_not_block_deadlines_or_cleanup(monkeypatch, scope):
    from httpx import ASGITransport, AsyncClient

    entered = threading.Event()
    release = threading.Event()
    model_entered = threading.Event()
    model_release = threading.Event()

    def write(message):
        if message.startswith("U1_DIAGNOSTIC "):
            entered.set()
            assert release.wait(5)
        return len(message)

    monkeypatch.setattr(sys, "stderr", Mock(write=Mock(side_effect=write)))

    def hang():
        model_entered.set()
        assert model_release.wait(5)

    runtime = Mock(spec=["predict", "close"])
    runtime.predict.side_effect = lambda inputs: hang() if scope == "worker" else inputs

    def load(control):
        if scope == "startup":
            hang()
        return runtime

    app = create_app(
        load,
        timeout=0.1 if scope == "http" else 2,
        inference_timeout=0.2,
        load_timeout=0.1 if scope == "startup" else 2,
    )
    app.state.request_exit = Mock()

    async def slow_body():
        yield b'{"inputs":'
        await asyncio.sleep(5)

    async def exercise():
        started = time.monotonic()
        if scope == "startup":
            with pytest.raises(RuntimeError, match="Model startup deadline exceeded"):
                async with app.router.lifespan_context(app):
                    pytest.fail("hung loader became ready")
            assert time.monotonic() - started < 2
            assert entered.is_set()
            return
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            if scope == "http":
                assert (await client.post("/infer", content=slow_body())).status_code == 504
                assert await asyncio.to_thread(entered.wait, 1)
                assert (await client.get("/readyz")).status_code == 200
                assert (await client.post("/infer", json={"inputs": ["next"]})).status_code == 200
            else:
                active = asyncio.create_task(client.post("/infer", json={"inputs": ["first"]}))
                assert await asyncio.to_thread(model_entered.wait, 1)
                queued = asyncio.create_task(client.post("/infer", json={"inputs": ["queued"]}))
                for _ in range(100):
                    if "guardrail_inference_queue_depth 1" in (await client.get("/metrics")).text:
                        break
                    await asyncio.sleep(0.001)
                else:
                    pytest.fail("request did not enter the queue")
                responses = await asyncio.wait_for(asyncio.gather(active, queued), 1)
                assert [response.status_code for response in responses] == [504, 503]
                assert await asyncio.to_thread(entered.wait, 1)
                app.state.request_exit.assert_called_once()
                assert (await client.get("/readyz")).status_code == 503
                assert runtime.predict.call_count == 1
                model_release.set()
        assert time.monotonic() - started < 2
        assert not release.is_set(), "shutdown waited for the diagnostic sink"
        runtime.close.assert_called_once()

    try:
        asyncio.run(asyncio.wait_for(exercise(), 3))
    finally:
        model_release.set()
        release.set()


@pytest.mark.parametrize("warmup", [True, False])
def test_native_diagnostic_is_operator_only(warmup):
    from httpx import ASGITransport, AsyncClient

    from u1_benchmark import cli_events

    runtime = Mock()
    runtime.rule_report.return_value = None
    diagnostic = cli_events.error_record(TimeoutError("PRIVATE"), phase="inference")
    error = cli_events.NativeFailure({**diagnostic, "precision_error_type": "PrecisionError"})
    error.record["message"] = "PRIVATE"
    runtime.predict.side_effect = error
    app = create_app(lambda control: runtime, warmup_text="warmup" if warmup else None)
    writer = app.state.server_writer = Mock()

    async def exercise():
        if warmup:
            with pytest.raises(RuntimeError, match="Inference runtime failed to initialize"):
                async with app.router.lifespan_context(app):
                    pytest.fail("Failed warm-up must not expose a ready server")
            return
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            response = await client.post("/infer", json={"inputs": ["PRIVATE"]})
            assert response.status_code == 500
            assert response.json() == {"error": "Inference failed"}
            assert (await client.get("/readyz")).status_code == 503

    asyncio.run(exercise())
    runtime.close.assert_called_once()
    writer.write.assert_called_once()
    line = writer.write.call_args.args[0]
    assert "PRIVATE" not in line
    assert json.loads(line.removeprefix("U1_DIAGNOSTIC ")) == {
        **diagnostic,
        "precision_error_type": "PrecisionError",
    }


def test_readiness_warmup_and_failure():
    from httpx import ASGITransport, AsyncClient

    runtime = Mock()
    runtime.predict.side_effect = [[{"label": "OK"}], [{"label": "OK"}], RuntimeError("private")]
    runtime.rule_report.return_value = {"applied": ["c8"], "skipped": {}}
    app = create_app(lambda control: runtime, warmup_text="warmup")

    async def exercise():
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            assert (await client.get("/livez")).status_code == 200
            assert (await client.get("/readyz")).json()["rules"]["applied"] == ["c8"]
            assert (await client.post("/infer", json={"inputs": [1]})).status_code == 400
            assert (await client.post("/infer", content=b"a" * 1_000_001)).status_code == 400
            assert (await client.post("/infer", json={"inputs": ["input"]})).json() == {
                "outputs": [{"label": "OK"}]
            }
            error = await client.post("/infer", json={"inputs": ["input"]})
            assert error.status_code == 500
            assert error.json() == {"error": "Inference failed"}
            assert (await client.get("/readyz")).status_code == 503
            assert (await client.get("/livez")).status_code == 503
            assert (await client.post("/infer", json={"inputs": ["input"]})).status_code == 503
            assert "guardrail_inference_executions_total 2" in (await client.get("/metrics")).text

    asyncio.run(exercise())
    assert runtime.predict.call_args_list[0].args == (["warmup"],)
    runtime.close.assert_called_once()


def test_timeout_does_not_release_active_worker_and_expired_queue_item_is_removed():
    from httpx import ASGITransport, AsyncClient

    entered = threading.Event()
    release = threading.Event()
    calls = []

    def predict(inputs):
        calls.append(inputs)
        entered.set()
        assert release.wait(5)
        return [{"label": "OK"}]

    runtime = Mock(spec=["predict", "close"])
    runtime.predict.side_effect = predict
    app = create_app(lambda control: runtime, queue_size=1, timeout=0.5)

    async def exercise():
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            active = asyncio.create_task(client.post("/infer", json={"inputs": ["first"]}))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                queued = asyncio.create_task(client.post("/infer", json={"inputs": ["queued"]}))
                for _ in range(100):
                    if "guardrail_inference_queue_depth 1" in (await client.get("/metrics")).text:
                        break
                    await asyncio.sleep(0.001)
                else:
                    pytest.fail("request did not enter the queue")
                assert (
                    await client.post("/infer", json={"inputs": ["overflow"]})
                ).status_code == 503
                assert (await active).status_code == 504
                assert (await queued).status_code == 504
                assert "guardrail_inference_queue_depth 0" in (await client.get("/metrics")).text
                assert calls == [["first"]]
            finally:
                release.set()
            assert (await client.post("/infer", json={"inputs": ["next"]})).status_code == 200

    asyncio.run(exercise())
    assert calls == [["first"], ["next"]]
    runtime.close.assert_called_once()


@pytest.mark.parametrize("flag", ["timeout", "load_timeout", "inference_timeout"])
@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_deadlines_fail_before_loading(flag, value):
    with pytest.raises(ValueError, match="positive finite"):
        create_app(Mock(), **{flag: value})


def test_http_budget_includes_body_and_queue_but_does_not_shorten_model_budget():
    from httpx import ASGITransport, AsyncClient

    started = threading.Event()
    release = threading.Event()
    second = threading.Event()
    finish = threading.Event()

    def predict(rows):
        if rows == ["first"]:
            started.set()
            assert release.wait(3)
        if rows == ["second"]:
            second.set()
            assert finish.wait(3)
        return rows

    runtime = Mock(spec=["predict"], predict=Mock(side_effect=predict))
    app = create_app(lambda control: runtime, timeout=0.4, inference_timeout=1.5)

    async def slow():
        yield b'{"inputs":'
        await asyncio.sleep(3)

    async def exercise():
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            assert (await client.post("/infer", content=slow())).status_code == 504
            runtime.predict.assert_not_called()
            first = asyncio.create_task(client.post("/infer", json={"inputs": ["first"]}))
            try:
                assert await asyncio.to_thread(started.wait, 2)
                await asyncio.sleep(0.15)
                queued = asyncio.create_task(client.post("/infer", json={"inputs": ["second"]}))
                assert (await first).status_code == 504
                release.set()
                assert await asyncio.to_thread(second.wait, 2)
                assert (await queued).status_code == 504
                await asyncio.sleep(0.05)
            finally:
                release.set()
                finish.set()
            response = await client.post("/infer", json={"inputs": ["third"]})
            assert response.json() == {"outputs": ["third"]}
            assert runtime.predict.call_count == 3

    asyncio.run(exercise())


@pytest.mark.parametrize("raises", [False, True])
def test_model_completion_survives_expired_http_future(raises):
    from httpx import ASGITransport, AsyncClient

    entered = threading.Event()
    release = threading.Event()

    def predict(inputs):
        entered.set()
        assert release.wait(5)
        if raises:
            raise RuntimeError("private model failure")
        return inputs

    runtime = Mock(spec=["predict", "close"], predict=Mock(side_effect=predict))
    app = create_app(lambda control: runtime, timeout=0.1, inference_timeout=2)

    async def exercise():
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            assert (await client.post("/infer", json={"inputs": ["first"]})).status_code == 504
            assert entered.is_set()
            response, completion = app.state.active
            assert response.cancelled()
            assert not completion.done()
            app.state.drain()
            assert not completion.done()
            release.set()
            await asyncio.wait_for(asyncio.shield(completion), 1)
            assert app.state.active is None
            assert app.state.failure == ("Inference worker failed" if raises else None)
            runtime.predict.assert_called_once_with(["first"])
        runtime.close.assert_called_once()

    try:
        asyncio.run(exercise())
    finally:
        release.set()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup")
@pytest.mark.parametrize("native_session", [False, True])
def test_sigint_after_http_expiry_preserves_model_deadline(tmp_path, native_session):
    from test_serve_process import _serve

    with _serve(
        tmp_path, http_timeout=1.5, inference_timeout=5, native_session=native_session
    ) as server:
        server.wait_for(server.ready)
        assert server.request("/infer", ["hang"])[0] == 504
        server.wait_event("descendant")
        dispatched = next(e["at"] for e in server.events() if e["kind"] == "predict")
        server.process.send_signal(signal.SIGINT)
        deadline = dispatched + 5 + 10
        server.wait_failed_exit(deadline)
        assert time.monotonic() >= dispatched + 4.5
        server.assert_children_stopped(deadline)
        report = next(r for r in server.diagnostics() if r.get("scope") == "worker")
        assert report["limit_seconds"] == 5
        log = (tmp_path / "serve.log").read_text()
        assert "guardrail-tuner: Inference deadline exceeded" in log
        assert "Future exception was never retrieved" not in log


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup")
@pytest.mark.parametrize("native_session", [False, True])
def test_sigint_after_http_expiry_waits_for_valid_model_result(tmp_path, native_session):
    from test_serve_process import _serve

    with _serve(
        tmp_path, http_timeout=1.5, inference_timeout=15, native_session=native_session
    ) as server:
        server.wait_for(server.ready)
        assert server.request("/infer", ["slow"])[0] == 504
        dispatched = next(e["at"] for e in server.events() if e["kind"] == "predict")
        server.process.send_signal(signal.SIGINT)
        deadline = dispatched + 15
        code = server.process.wait(timeout=max(0, deadline - time.monotonic()))
        log = (tmp_path / "serve.log").read_text()
        assert code == 0, log
        assert time.monotonic() >= dispatched + 7
        assert not any(r.get("scope") == "worker" for r in server.diagnostics())
        server.assert_children_stopped(deadline)
        assert "Traceback" not in log


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup")
@pytest.mark.parametrize("native_session", [False, True])
def test_second_sigint_after_http_expiry_breaks_model_wait(tmp_path, native_session):
    from test_serve_process import _serve

    with _serve(
        tmp_path, http_timeout=1.5, inference_timeout=60, native_session=native_session
    ) as server:
        server.wait_for(server.ready)
        assert server.request("/infer", ["hang"])[0] == 504
        server.wait_event("descendant")
        server.process.send_signal(signal.SIGINT)
        # Uvicorn starts shutdown on its next 100 ms main-loop tick.
        time.sleep(0.3)
        assert server.process.poll() is None
        deadline = time.monotonic() + 10
        server.process.send_signal(signal.SIGINT)
        assert server.process.wait(timeout=10) == 0
        server.assert_children_stopped(deadline)
        assert not any(r.get("scope") == "worker" for r in server.diagnostics())


def test_send_has_one_budget_and_does_not_retry(monkeypatch):
    from guardrail_tuner import serving

    calls = []
    monkeypatch.setattr(serving, "SEND_GRACE", 0.05)

    async def send(message):
        calls.append(message["type"])
        if message["type"] == "http.response.body":
            await asyncio.sleep(2)

    async def response(scope, receive, send):
        await send({"type": "http.response.start"})
        await send({"type": "http.response.body"})
        pytest.fail("blocked send was not cancelled")

    async def exercise():
        await asyncio.wait_for(serving._BoundedSend(response)({"type": "http"}, None, send), 1)

    asyncio.run(exercise())
    assert calls == ["http.response.start", "http.response.body"]


@pytest.mark.parametrize("raises", [False, True])
def test_deadline_precedes_late_result_or_exception(monkeypatch, raises):
    from guardrail_tuner import serve_process

    # Delay observation on the event loop until the worker has already completed.
    clock = Mock()
    clock.monotonic.return_value = 1.0
    monkeypatch.setattr(serve_process, "time", clock)

    def operation():
        clock.monotonic.return_value = 5.0
        if raises:
            raise RuntimeError("late response")
        return "late response"

    async def exercise():
        control = serve_process.WorkerControl()
        try:
            with pytest.raises(serve_process.WorkerDeadlineExceeded):
                await control.call(operation, 3.0)
        finally:
            await control.stop(None)

    asyncio.run(exercise())


def test_uvicorn_stalled_before_response_start_aborts_transport(monkeypatch):
    import uvicorn

    from guardrail_tuner import serving

    monkeypatch.setattr(serving, "SEND_GRACE", 0.1)

    async def exercise():
        loop = asyncio.get_running_loop()
        state = uvicorn.Server(uvicorn.Config("unused")).server_state
        app = create_app(Mock())
        paused = asyncio.Event()

        async def backpressure(scope, receive, send):
            # Emulate the transport high-water callback before the first send.
            protocol.pause_writing()
            paused.set()
            await app(scope, receive, send)

        config = uvicorn.Config(backpressure, access_log=False, ws="none")
        protocol = serving._http_protocol()(config=config, server_state=state, app_state={})
        async with await loop.create_server(lambda: protocol, "127.0.0.1", 0) as listener:
            reader, writer = await asyncio.open_connection(*listener.sockets[0].getsockname())
            try:
                writer.write(b"GET /livez HTTP/1.1\r\nHost: localhost\r\n\r\n")
                await writer.drain()
                await asyncio.wait_for(paused.wait(), 1)
                assert await asyncio.wait_for(reader.read(), 1) == b""
                assert not state.connections
                if state.tasks:
                    await asyncio.wait_for(asyncio.gather(*state.tasks), 1)
            finally:
                writer.close()
                await writer.wait_closed()

    asyncio.run(exercise())
