import asyncio
import threading
from unittest.mock import Mock

import pytest

from guardrail_tuner.serving import create_app

pytest.importorskip("fastapi")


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
