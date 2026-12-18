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
    app = create_app(lambda: runtime, warmup_text="warmup")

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
    app = create_app(lambda: runtime, queue_size=1, timeout=0.5)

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
