"""Real local HTTP and worker-protocol tests, without model downloads or CUDA."""

import json
import queue
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from io import StringIO
from unittest.mock import Mock

import pytest

from guardrail_tuner import u1_bridge
from guardrail_tuner.chat_api import MAX_BODY_BYTES, APIError, ChatAPI, InputRejected
from u1_benchmark import cli_integration
from u1_benchmark.contracts import validate_response
from u1_benchmark.messages import UnsupportedInput, messages

USER = [{"role": "user", "content": "Library hours?"}]
ASSISTANT = [{"role": "assistant", "content": "Nine oclock."}]


@contextmanager
def serving(monkeypatch, runtime, *, spec=None):
    servers = queue.Queue()
    factory = u1_bridge.HTTPServer
    load = Mock(return_value=runtime)

    def create(address, handler):
        server = factory(address, handler)
        servers.put(server)
        return server

    with monkeypatch.context() as patch:
        patch.setattr("socket.getfqdn", lambda address: "localhost")
        patch.setattr(u1_bridge, "HTTPServer", create)
        patch.setattr(u1_bridge, "load_native", load)
        config = {"variant": spec or {"adapter": "fixture", "weights": {"repo": "test/guard"}}}
        thread = threading.Thread(target=u1_bridge.serve_native, args=(config, 0), daemon=True)
        thread.start()
        server = servers.get(timeout=5)
        try:
            yield f"http://127.0.0.1:{server.server_port}", load
        finally:
            server.shutdown()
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


def api_for(predict):
    return ChatAPI(
        predict=predict,
        model_id="test/guard",
        enabled=True,
        messages=messages,
        response=validate_response,
        failure=Mock(),
    )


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
    runtime = Mock()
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
    predict = Mock()
    api = api_for(predict)
    with pytest.raises(APIError) as caught:
        api.dispatch(
            "POST", "/v1/chat/completions", {"model": "test/guard", "messages": USER, **change}
        )
    assert caught.value.status == 400
    assert "secret" not in json.dumps(caught.value.body) and "private" not in str(caught.value)
    predict.assert_not_called()
    assert not api.unavailable


def test_http_rejections_keep_runtime_alive(monkeypatch, capsys):
    runtime = Mock()
    runtime.predict.side_effect = [InputRejected(), [{"label": "safe"}]]
    with serving(monkeypatch, runtime) as (url, _):
        for path, method, raw, expected in [
            ("/v1/chat/completions", "POST", b"{private", 400),
            ("/v1/chat/completions", "POST", b'{"private": NaN}', 400),
            ("/v1/models", "POST", b"{}", 405),
            ("/v1/chat/completions", "GET", None, 405),
            ("/v1/models", "WHATEVER", None, 405),
            ("/unknown", "GET", None, 404),
        ]:
            status, result = request(url, path, raw=raw, method=method)
            assert status == expected and "error" in result
        assert (
            request(
                url,
                "/v1/chat/completions",
                raw=b"x",
                headers={
                    "Content-Length": str(MAX_BODY_BYTES + 1),
                },
            )[0]
            == 413
        )
        assert (
            request(url, "/v1/chat/completions", {"model": "private", "messages": USER})[0] == 404
        )
        runtime.predict.assert_not_called()
        body = {"model": "test/guard", "messages": USER}
        assert request(url, "/v1/chat/completions", body)[0] == 400
        assert request(url, "/v1/chat/completions", body)[0] == 200
    runtime.close.assert_called_once()
    assert "private" not in capsys.readouterr().err


@pytest.mark.parametrize("failure", [RuntimeError("HF_TOKEN=private"), ValueError("private bug")])
def test_runtime_failure_is_fatal_and_safe(monkeypatch, capsys, failure):
    runtime = Mock()
    runtime.predict.side_effect = failure
    with serving(monkeypatch, runtime) as (url, load):
        body = {"model": "test/guard", "messages": USER}
        for status in (500, 503):
            actual, result = request(url, "/v1/chat/completions", body)
            assert actual == status and "private" not in json.dumps(result)
        assert request(url, "/infer", {"inputs": ["another"]})[0] == 503
        runtime.predict.assert_called_once()
        load.assert_called_once()
    runtime.close.assert_called_once()
    assert "private" not in capsys.readouterr().err


def test_local_model_alias_and_exported_runtime(monkeypatch):
    for adapter, expected in [("fixture", 200), ("exported_sequence_classification", 404)]:
        runtime = Mock()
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
    predict = Mock()
    with pytest.raises(APIError) as caught:
        api_for(predict).dispatch("POST", "/v1/chat/completions", body)
    assert caught.value.status == 400
    predict.assert_not_called()


@pytest.mark.parametrize(
    "output",
    [
        [],
        [{"label": "safe", "metadata": "private"}],
        [{"label": "safe", "scores": {"safe": float("nan")}, "score_type": "logits"}],
    ],
)
def test_invalid_native_output_is_runtime_failure(output):
    api = api_for(Mock(return_value=output))
    with pytest.raises(APIError) as caught:
        api.dispatch("POST", "/v1/chat/completions", {"model": "test/guard", "messages": USER})
    assert caught.value.status == 500 and "private" not in json.dumps(caught.value.body)
    api.failure.assert_called_once()
    assert api.unavailable


def test_historical_runtime_retains_infer_only(monkeypatch):
    from guardrail_tuner import execution

    runtime = Mock()
    runtime.predict.return_value = [{"label": "historical"}]
    server = None

    def check(address, handler):
        nonlocal server
        server = u1_bridge.HTTPServer(address, handler)
        original = server.serve_forever

        def exercise():
            thread = threading.Thread(target=original, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                assert request(url, "/v1/models")[0] == 404
                assert (
                    request(url, "/v1/chat/completions", {"model": "x", "messages": USER})[0] == 404
                )
                assert request(url, "/infer", {"inputs": ["text"]}) == (
                    200,
                    {"outputs": [{"label": "historical"}]},
                )
            finally:
                server.shutdown()
                thread.join(timeout=5)
            assert not thread.is_alive()

        server.serve_forever = exercise
        return server

    monkeypatch.setattr("socket.getfqdn", lambda address: "localhost")
    monkeypatch.setattr(execution, "Inference", Mock(return_value=runtime))
    monkeypatch.setattr(execution, "HTTPServer", check)
    execution.serve({"rules": []}, 0)
    runtime.predict.assert_called_once_with(["text"])
