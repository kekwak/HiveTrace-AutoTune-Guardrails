"""Real local HTTP and worker-protocol tests, without model downloads or CUDA."""

import asyncio
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import replace
from io import StringIO
from unittest.mock import Mock

import pytest

from guardrail_tuner import u1_bridge
from guardrail_tuner.chat_api import APIError, ChatAPI, InputRejected
from guardrail_tuner.serving import MAX_BODY_BYTES, create_app
from u1_benchmark import cli_integration
from u1_benchmark.contracts import validate_response
from u1_benchmark.messages import UnsupportedInput, messages

USER = [{"role": "user", "content": "Library hours?"}]
ASSISTANT = [{"role": "assistant", "content": "Nine oclock."}]
NATIVE_ROUTES = ("/classify", "/v1/completions", "/v1/chat/completions")


def route_body(path, text="Library hours?", *, model="test/guard"):
    if path == "/infer":
        return {"inputs": [text] if isinstance(text, str) else text}
    key = {"/classify": "input", "/v1/completions": "prompt"}.get(path, "messages")
    if key == "messages":
        text = [{"role": "user", "content": text}]
    return {"model": model, key: text}


def native_results(path, result):
    if path == "/infer":
        return result["outputs"]
    if path == "/classify":
        assert [row["index"] for row in result["data"]] == list(range(len(result["data"])))
        return [
            {key: value for key, value in row.items() if key != "index"} for row in result["data"]
        ]
    choices = result["choices"]
    assert [choice["index"] for choice in choices] == list(range(len(choices)))
    for choice in choices:
        assert choice["finish_reason"] == "stop" and choice["logprobs"] is None
    return [
        json.loads(choice["text"] if path == "/v1/completions" else choice["message"]["content"])
        for choice in choices
    ]


@contextmanager
def serving(monkeypatch, runtime, *, spec=None):
    import uvicorn

    load = Mock(return_value=runtime)
    spec = spec or {"adapter": "fixture", "weights": {"repo": "test/guard"}}
    enabled = spec["adapter"] != "exported_sequence_classification"
    app = create_app(
        load,
        allow_messages=enabled,
        chat=(
            ChatAPI(
                model_id=spec.get("weights", {}).get("repo", "guardrail"),
                messages=messages,
                response=validate_response,
            )
            if enabled
            else None
        ),
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error", ws="none"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            until = time.monotonic() + 5
            while not server.started:
                assert thread.is_alive(), "HTTP server failed during startup"
                assert time.monotonic() < until, "HTTP server startup timed out"
                time.sleep(0.005)
            yield f"http://127.0.0.1:{listener.getsockname()[1]}", load
        finally:
            server.should_exit = True
            thread.join(timeout=5)
        assert not thread.is_alive()


def request(url, path, body=None, *, method=None, raw=None, headers=None):
    data = raw if raw is not None else json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        response = urllib.request.urlopen(req, timeout=5)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        return response.status, json.load(response)


def api_for():
    return ChatAPI(
        model_id="test/guard",
        messages=messages,
        response=validate_response,
    )


@pytest.mark.parametrize("kind,path", [("classify", "/classify"), ("text", "/v1/completions")])
def test_text_api_helpers_preserve_inputs_outputs_and_configuration(kind, path):
    chat = api_for()
    api = replace(chat, kind=kind)
    texts = [" first ", "second"]
    body = route_body(path, texts)
    assert api.parse(body) == texts
    assert body == route_body(path, texts)
    assert api.models() == chat.models() and chat.kind == "chat"
    outputs = [{"label": "safe"}, {"label": "unsafe", "generated_tokens": 1}]
    result = api.completion(outputs)
    assert native_results(path, result) == outputs
    assert outputs == [{"label": "safe"}, {"label": "unsafe", "generated_tokens": 1}]
    assert api.completion(outputs)["id"] != result["id"]


@pytest.mark.parametrize("kind", ["classify", "text", "chat"])
@pytest.mark.parametrize(
    "outputs",
    [None, {}, [], [{"label": "safe"}, {"label": ""}], [{"label": "safe", "metadata": "private"}]],
)
def test_api_completion_helpers_reject_invalid_native_outputs(kind, outputs):
    with pytest.raises(ValueError):
        replace(api_for(), kind=kind).completion(outputs)


@pytest.mark.parametrize("path", NATIVE_ROUTES[:2])
@pytest.mark.parametrize(
    "texts", ["  Library hours?  ", ["first"], ["first", "second"], ["x"] * 128]
)
def test_text_routes_batch_contract_and_native_parity(path, texts):
    from fastapi.testclient import TestClient

    natives = [
        {"label": "safe"},
        {
            "label": '{"injection":"safe","safety":"unsafe"}',
            "scores": {"injection:safe": 0.8, "safety:unsafe": 0.7},
            "score_type": "independent_probabilities",
        },
        {"label": "unsafe", "category": "S1", "generated_tokens": 4},
    ]
    inputs = [texts] if isinstance(texts, str) else texts
    expected = [natives[i % len(natives)] for i in range(len(inputs))]
    runtime = Mock(spec=["predict", "close"])
    runtime.predict.return_value = expected
    with TestClient(
        create_app(lambda control: runtime, allow_messages=True, chat=api_for())
    ) as client:
        body = route_body(path, texts)
        if path == "/classify":
            del body["model"]
        else:
            body.update(n=1, stream=False)
        response = client.post(path, json=body)
        assert response.status_code == 200
        result = response.json()
        assert set(result) == {
            "id",
            "object",
            "model",
            "created",
            "data" if path == "/classify" else "choices",
        }
        assert isinstance(result["id"], str) and result["id"]
        assert type(result["created"]) is int and result["model"] == "test/guard"
        assert result["object"] == ("list" if path == "/classify" else "text_completion")
        assert native_results(path, result) == expected
        runtime.predict.assert_called_once_with(inputs)
        assert client.post("/infer", json={"inputs": inputs}).json() == {"outputs": expected}
        for text, native in zip(inputs[:3], expected[:3]):
            runtime.predict.return_value = [native]
            chat = client.post(
                "/v1/chat/completions", json=route_body("/v1/chat/completions", text)
            )
            assert chat.status_code == 200
            assert native_results("/v1/chat/completions", chat.json()) == [native]
    runtime.close.assert_called_once()


@pytest.mark.parametrize("path", NATIVE_ROUTES[:2])
@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        " \t\n",
        [],
        [""],
        ["valid", " "],
        ["valid", 1],
        [True],
        [["text"]],
        USER,
        1,
        {},
        ["x"] * 129,
    ],
)
def test_text_routes_reject_invalid_inputs_atomically(path, value):
    from fastapi.testclient import TestClient

    runtime = Mock(spec=["predict", "close"])
    with TestClient(create_app(lambda control: runtime, chat=api_for())) as client:
        response = client.post(path, json=route_body(path, value))
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_request"
        runtime.predict.assert_not_called()
        assert client.get("/readyz").status_code == 200


@pytest.mark.parametrize("path", NATIVE_ROUTES[:2])
@pytest.mark.parametrize(
    "change",
    [
        {"model": None},
        {"model": 1},
        {"user": "private"},
        {"messages": USER},
        {"temperature": 0},
        {"max_tokens": 1},
        {"max_completion_tokens": 1},
        {"tools": []},
        {"stop": "x"},
        {"logprobs": 0},
        {"echo": False},
        {"suffix": "private"},
        {"best_of": 1},
        {"n": True},
        {"n": 1.0},
        {"n": 2},
        {"n": None},
        {"stream": True},
        {"stream": 0},
        {"stream": None},
    ],
)
def test_text_routes_reject_unsupported_options(path, change):
    from fastapi.testclient import TestClient

    runtime = Mock(spec=["predict", "close"])
    with TestClient(create_app(lambda control: runtime, chat=api_for())) as client:
        response = client.post(path, json={**route_body(path), **change})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_request"
        assert "private" not in response.text
        runtime.predict.assert_not_called()


@pytest.mark.parametrize(
    "path,body",
    [(path, body) for path in NATIVE_ROUTES[:2] for body in (None, [], {}, {"model": "test/guard"})]
    + [
        ("/v1/completions", {"prompt": "valid"}),
        ("/classify", {"input": "valid", "n": 1}),
        ("/classify", {"input": "valid", "stream": False}),
    ],
)
def test_text_routes_required_and_route_specific_fields(path, body):
    from fastapi.testclient import TestClient

    runtime = Mock(spec=["predict", "close"])
    with TestClient(create_app(lambda control: runtime, chat=api_for())) as client:
        response = client.post(
            path, content=json.dumps(body), headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 400
        runtime.predict.assert_not_called()


@pytest.mark.parametrize("path", NATIVE_ROUTES)
def test_native_route_body_budget_and_utf8_rejection(path):
    from fastapi.testclient import TestClient

    runtime = Mock(spec=["predict", "close"])
    with TestClient(create_app(lambda control: runtime, chat=api_for())) as client:
        # No Content-Length: exercise the streamed-body limit rather than the header shortcut.
        response = client.post(path, content=iter([b"x" * MAX_BODY_BYTES, b"x"]))
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "request_too_large"
        response = client.post(path, content=json.dumps(route_body(path, "\ud800")))
        assert response.status_code == 400
        runtime.predict.assert_not_called()


@pytest.mark.parametrize("path", NATIVE_ROUTES)
def test_native_route_body_deadline_is_safe_and_recoverable(path):
    from httpx import ASGITransport, AsyncClient

    runtime = Mock(spec=["predict", "close"])
    runtime.predict.return_value = [{"label": "safe"}]
    app = create_app(lambda control: runtime, chat=api_for(), timeout=0.05)

    async def slow():
        yield b'{"private":'
        await asyncio.sleep(5)

    async def exercise():
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            response = await client.post(path, content=slow())
            assert response.status_code == 504
            assert response.json()["error"]["code"] == "timeout"
            assert "private" not in response.text
            runtime.predict.assert_not_called()
            assert (await client.post(path, json=route_body(path))).status_code == 200

    asyncio.run(exercise())
    runtime.close.assert_called_once()


@pytest.mark.parametrize("path", NATIVE_ROUTES)
def test_native_route_inference_deadline_is_fatal_across_routes(path):
    from httpx import ASGITransport, AsyncClient

    release, finished = threading.Event(), threading.Event()

    def predict(inputs):
        try:
            assert release.wait(3)
            return [{"label": "safe"}]
        finally:
            finished.set()

    runtime = Mock(spec=["predict", "close"])
    runtime.predict.side_effect = predict
    runtime.close.side_effect = release.set
    app = create_app(lambda control: runtime, chat=api_for(), timeout=2, inference_timeout=0.05)
    app.state.request_exit = Mock()

    async def exercise():
        try:
            async with (
                app.router.lifespan_context(app),
                AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
            ):
                response = await client.post(path, json=route_body(path))
                assert response.status_code == 504
                assert response.json()["error"]["code"] == "timeout"
                for target in NATIVE_ROUTES:
                    response = await client.post(target, json=route_body(target))
                    assert response.status_code == 503
                    assert response.json()["error"]["code"] == "runtime_unavailable"
                assert (await client.post("/infer", json=route_body("/infer"))).status_code == 503
                assert (await client.get("/readyz")).status_code == 503
        finally:
            release.set()

    asyncio.run(exercise())
    assert finished.wait(2)
    runtime.predict.assert_called_once()
    runtime.close.assert_called_once()
    app.state.request_exit.assert_called_once()


@pytest.mark.parametrize("inputs", [USER, ASSISTANT, USER + ASSISTANT])
@pytest.mark.parametrize(
    "native",
    [
        {"label": "safe"},
        {
            "label": "native-7",
            "scores": {"native-7": 0.8, "native-2": 0.2},
            "score_type": "probabilities",
        },
        {"label": "unsafe", "category": "S1", "generated_tokens": 4},
    ],
)
def test_http_native_result_and_legacy_infer(monkeypatch, inputs, native):
    runtime = Mock(spec=["predict", "close"])
    runtime.predict.side_effect = lambda rows: [native for _ in rows]
    with serving(monkeypatch, runtime) as (url, load):
        status, listing = request(url, "/v1/models")
        assert status == 200 and listing["object"] == "list"
        assert [row["id"] for row in listing["data"]] == ["test/guard"]
        status, result = request(
            url,
            "/v1/chat/completions",
            {
                "model": "test/guard",
                "messages": inputs,
                "n": 1,
                "stream": False,
            },
        )
        assert status == 200
        assert result["object"] == "chat.completion" and result["model"] == "test/guard"
        assert result["id"].startswith("chatcmpl-") and type(result["created"]) is int
        choice = result["choices"][0]
        assert choice["message"]["role"] == "assistant" and choice["finish_reason"] == "stop"
        assert json.loads(choice["message"]["content"]) == native
        assert "usage" not in result and "metadata" not in result
        runtime.predict.assert_called_once_with([inputs])
        assert request(url, "/infer", {"messages": inputs}) == (200, {"outputs": [native]})
        assert request(url, "/infer", {"inputs": ["text"]}) == (200, {"outputs": [native]})
    load.assert_called_once()
    runtime.close.assert_called_once()


@pytest.mark.parametrize(
    "change",
    [
        {"n": True},
        {"n": 2},
        {"n": 1.0},
        {"stream": True},
        {"stream": 0},
        {"stream": None},
        {"temperature": 0},
        {"max_tokens": 10},
        {"tools": []},
        {"messages": "text"},
        {"messages": []},
        {"messages": [{"role": "system", "content": "secret"}]},
        {"messages": USER + ASSISTANT + USER},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "private"}]}]},
        {"messages": [{"role": "user", "content": "private", "name": "secret"}]},
    ],
)
def test_invalid_chat_never_calls_model(change):
    api = api_for()
    with pytest.raises(APIError) as caught:
        api.parse({"model": "test/guard", "messages": USER, **change})
    assert caught.value.status == 400
    assert "secret" not in json.dumps(caught.value.body) and "private" not in str(caught.value)


@pytest.mark.parametrize("path", NATIVE_ROUTES)
def test_http_rejections_keep_runtime_alive(monkeypatch, capsys, path):
    runtime = Mock(spec=["predict", "close"])
    runtime.predict.side_effect = [InputRejected(), [{"label": "safe"}], [{"label": "safe"}]]
    with serving(monkeypatch, runtime) as (url, _):
        for target, method, raw, expected in [
            (path, "POST", b"{private", 400),
            (path, "POST", b'{"private": NaN}', 400),
            ("/v1/models", "POST", b"{}", 405),
            (path, "GET", None, 405),
            (path, "PUT", b"{}", 405),
            ("/v1/models", "WHATEVER", None, 405),
            ("/unknown", "GET", None, 404),
        ]:
            status, result = request(url, target, raw=raw, method=method)
            assert status == expected and "error" in result
            assert isinstance(result["error"], dict)
            if expected == 405:
                assert result["error"]["code"] == "method_not_allowed"
        assert (
            request(
                url,
                path,
                raw=b"x",
                headers={
                    "Content-Length": str(MAX_BODY_BYTES + 1),
                },
            )[0]
            == 413
        )
        assert request(url, path, route_body(path, model="private"))[0] == 404
        runtime.predict.assert_not_called()
        body = route_body(path)
        status, result = request(url, path, body)
        assert status == 400 and result["error"]["code"] == "unsupported_input"
        assert request(url, path, body)[0] == 200
        assert request(url, "/infer", {"inputs": ["text"]})[0] == 200
    runtime.close.assert_called_once()
    assert "private" not in capsys.readouterr().err


@pytest.mark.parametrize("failure", [RuntimeError("HF_TOKEN=private"), ValueError("private bug")])
@pytest.mark.parametrize("path", NATIVE_ROUTES)
def test_runtime_failure_is_fatal_and_safe(monkeypatch, capsys, failure, path):
    runtime = Mock(spec=["predict", "close"])
    runtime.predict.side_effect = failure
    with serving(monkeypatch, runtime) as (url, load):
        actual, result = request(url, path, route_body(path))
        assert actual == 500 and result["error"]["code"] == "inference_failed"
        for target in NATIVE_ROUTES:
            actual, result = request(url, target, route_body(target))
            assert actual == 503 and "private" not in json.dumps(result)
        assert request(url, "/infer", {"inputs": ["another"]})[0] == 503
        runtime.predict.assert_called_once()
        load.assert_called_once()
    runtime.close.assert_called_once()
    assert "private" not in capsys.readouterr().err


def test_local_model_alias_and_exported_runtime(monkeypatch):
    for adapter, expected in [("fixture", 200), ("exported_sequence_classification", 404)]:
        runtime = Mock(spec=["predict", "close"])
        runtime.predict.return_value = [{"label": "safe"}]
        with serving(
            monkeypatch, runtime, spec={"adapter": adapter, "weights": {"path": "/private"}}
        ) as (url, _):
            status, result = request(url, "/v1/models")
            assert status == expected and "/private" not in json.dumps(result)
            if status == 200:
                assert result["data"][0]["id"] == "guardrail"
            assert (
                request(url, "/v1/chat/completions", {"model": "guardrail", "messages": USER})[0]
                == expected
            )
            for path in NATIVE_ROUTES[:2]:
                assert request(url, path, route_body(path, model="guardrail"))[0] == expected
            assert request(url, "/infer", {"inputs": ["text"]})[0] == 200


def test_worker_recovers_only_from_explicit_input_rejection(tmp_path, monkeypatch):
    from test_u1_v4_execution import CPUAdapter, variant

    spec = variant()
    native = CPUAdapter(spec, tmp_path)
    original_index = native.index

    def index(value):
        if value == "unsupported":
            raise UnsupportedInput("private input")
        if value == "too long":
            return {"total_tokens": spec["preparation"]["limit"] + 1}
        return original_index(value)

    native.index = index
    native.prepare_batch_backend = Mock(wraps=native.prepare_batch_backend)
    native.close = Mock(wraps=native.close)
    monkeypatch.setattr("u1_benchmark.v4_adapters.load_adapter", lambda *args: native)
    monkeypatch.setattr("u1_benchmark.v4_evidence.configure_gpu", lambda *args: None)
    calls = [{"operation": "load"}]
    calls += [
        {"operation": "predict", "inputs": value}
        for value in (
            ["unsupported"],
            ["too long"],
            ["valid", "unsupported"],
            ["valid", "too long"],
            [[{"role": "system", "content": "private"}]],
            ["valid"],
        )
    ]
    output = StringIO()
    cli_integration.infer_session(
        {"variant": spec, "environment": "/fixture", "batch_size": 1},
        StringIO("".join(json.dumps(call) + "\n" for call in calls)),
        output,
        tmp_path,
    )
    results = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [r["status"] for r in results] == [
        "ready",
        "invalid_input",
        "invalid_input",
        "invalid_input",
        "invalid_input",
        "invalid_input",
        "passed",
    ]
    assert native.requests == [["valid"]]
    native.prepare_batch_backend.assert_called_once_with([["valid"]])
    native.close.assert_called_once()
    assert "private" not in output.getvalue()


@pytest.mark.parametrize("error", [ValueError("private bug"), RuntimeError("private failure")])
def test_worker_index_fault_does_not_continue(tmp_path, monkeypatch, error):
    from test_u1_v4_execution import CPUAdapter, variant

    spec = variant()
    native = CPUAdapter(spec, tmp_path)
    native.index = Mock(side_effect=error)
    monkeypatch.setattr("u1_benchmark.v4_adapters.load_adapter", lambda *args: native)
    monkeypatch.setattr("u1_benchmark.v4_evidence.configure_gpu", lambda *args: None)
    calls = [{"operation": "load"}] + [{"operation": "predict", "inputs": ["valid"]}] * 2
    output = StringIO()
    cli_integration.infer_session(
        {"variant": spec, "environment": "/fixture", "batch_size": 1},
        StringIO("".join(json.dumps(call) + "\n" for call in calls)),
        output,
        tmp_path,
    )
    assert [json.loads(line)["status"] for line in output.getvalue().splitlines()] == [
        "ready",
        "failed",
    ]
    native.index.assert_called_once()
    assert native.requests == [] and native.closed
    assert "private" not in output.getvalue()


def test_bridge_invalid_input_does_not_close_runner():
    native = u1_bridge.NativeInference.__new__(u1_bridge.NativeInference)
    native.runner = Mock()
    native.runner.run.side_effect = [
        {"status": "invalid_input"},
        {"status": "passed", "outputs": [{"label": "safe"}]},
    ]
    native.metadata = {}
    with pytest.raises(InputRejected):
        native.predict([USER])
    assert native.predict([USER]) == [{"label": "safe"}]
    native.runner.close.assert_not_called()


@pytest.mark.parametrize("body", [None, [], {}, {"model": "test/guard"}, {"messages": USER}])
def test_missing_chat_fields(body):
    with pytest.raises(APIError) as caught:
        api_for().parse(body)
    assert caught.value.status == 400


@pytest.mark.parametrize(
    "output",
    [
        [],
        [{"label": "safe", "metadata": "private"}],
        [{"label": "safe", "scores": {"safe": float("nan")}, "score_type": "logits"}],
    ],
)
@pytest.mark.parametrize("path", NATIVE_ROUTES)
def test_invalid_native_output_is_runtime_failure(monkeypatch, output, path):
    runtime = Mock(spec=["predict", "close"])
    runtime.predict.return_value = output
    with serving(monkeypatch, runtime) as (url, _):
        body = route_body(path)
        status, result = request(url, path, body)
        assert status == 500 and "private" not in json.dumps(result)
        assert request(url, path, body)[0] == 503
        assert request(url, "/readyz")[0] == 503
        runtime.predict.assert_called_once()
    runtime.close.assert_called_once()


def test_historical_runtime_retains_infer_only(monkeypatch):
    from fastapi.testclient import TestClient

    runtime = Mock(spec=["predict", "close"])
    runtime.predict.return_value = [{"label": "historical"}]
    with TestClient(create_app(lambda control: runtime)) as client:
        assert client.get("/v1/models").status_code == 404
        for path in NATIVE_ROUTES[:2]:
            assert client.post(path, json=route_body(path)).status_code == 404
        assert (
            client.post("/v1/chat/completions", json={"model": "x", "messages": USER}).status_code
            == 404
        )
        result = client.post("/infer", json={"inputs": ["text"]})
        assert result.status_code == 200
        assert result.json() == {"outputs": [{"label": "historical"}]}
    runtime.predict.assert_called_once_with(["text"])
    runtime.close.assert_called_once()


@pytest.mark.parametrize(
    "first_path,other",
    [
        ("/infer", "/classify"),
        ("/classify", "/v1/completions"),
        ("/v1/completions", "/v1/chat/completions"),
        ("/v1/chat/completions", "/infer"),
    ],
)
def test_native_routes_share_serial_worker_queue_and_overflow(first_path, other):
    from httpx import ASGITransport, AsyncClient

    entered, release = threading.Event(), threading.Event()
    calls = []

    def predict(inputs):
        calls.append(inputs)
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
        return [{"label": "safe"}]

    runtime = Mock(spec=["predict", "close"])
    runtime.predict.side_effect = predict
    load = Mock(return_value=runtime)
    app = create_app(load, allow_messages=True, chat=api_for(), queue_size=1, timeout=5)

    async def exercise():
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            active = asyncio.create_task(
                client.post(first_path, json=route_body(first_path, "first"))
            )
            queued = None
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                queued = asyncio.create_task(client.post(other, json=route_body(other, "second")))
                for _ in range(200):
                    metrics = (await client.get("/metrics")).text
                    if "guardrail_inference_queue_depth 1" in metrics:
                        break
                    await asyncio.sleep(0.005)
                else:
                    pytest.fail("request did not enter the shared queue")
                overflow = await client.post(first_path, json=route_body(first_path, "overflow"))
                assert overflow.status_code == 503
                first_inputs = (
                    [[{"role": "user", "content": "first"}]]
                    if first_path == "/v1/chat/completions"
                    else ["first"]
                )
                second_inputs = (
                    [[{"role": "user", "content": "second"}]]
                    if other == "/v1/chat/completions"
                    else ["second"]
                )
                assert calls == [first_inputs]
                release.set()
                first, second = await asyncio.gather(active, queued)
                assert first.status_code == second.status_code == 200
                assert calls == [first_inputs, second_inputs]
                assert native_results(first_path, first.json()) == [{"label": "safe"}]
                assert native_results(other, second.json()) == [{"label": "safe"}]
                assert (await client.get("/readyz")).status_code == 200
                assert (
                    "guardrail_inference_executions_total 2" in (await client.get("/metrics")).text
                )
            finally:
                release.set()
                await asyncio.gather(
                    active, *([queued] if queued is not None else []), return_exceptions=True
                )

    asyncio.run(exercise())
    load.assert_called_once()
    runtime.close.assert_called_once()


@pytest.mark.parametrize("exported", [False, True])
def test_native_entrypoint_uses_shared_server(monkeypatch, exported):
    serve = Mock()
    load = Mock()
    monkeypatch.setattr(u1_bridge, "serve_http", serve)
    monkeypatch.setattr(u1_bridge, "load_native", load)
    config = {
        "variant": {
            "adapter": "exported_sequence_classification" if exported else "fixture",
            "weights": {"repo": "test/guard"},
        }
    }
    options = {
        "host": "127.0.0.1",
        "queue_size": 2,
        "timeout": 3,
        "inference_timeout": 4,
        "load_timeout": 5,
        "warmup_text": "warmup",
    }
    u1_bridge.serve_native(config, 1234, **options)
    serve.assert_called_once()
    args, kwargs = serve.call_args
    assert args[1] == 1234
    assert {key: kwargs[key] for key in options} == options
    assert kwargs["allow_messages"] is not exported
    if exported:
        assert kwargs.get("chat") is None
    else:
        assert kwargs["chat"].models()["data"][0]["id"] == "test/guard"
    control = object()
    args[0](control)
    load.assert_called_once_with(config, control)
