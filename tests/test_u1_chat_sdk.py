"""Executed with pinned OpenAI SDK in a separate development environment."""

import json
from unittest.mock import Mock

import pytest
from test_u1_chat_api import ASSISTANT, USER, request, serving

from guardrail_tuner.chat_api import InputRejected

openai = pytest.importorskip("openai", reason="Run the isolated OpenAI SDK integration step")


@pytest.mark.parametrize("inputs", [USER, ASSISTANT, USER + ASSISTANT])
def test_openai_sdk_models_chat_errors_and_recovery(monkeypatch, inputs):
    runtime = Mock(spec=["predict", "close"])
    runtime.predict.return_value = [
        {"label": "SAFE", "scores": {"SAFE": 0.9, "INJECTION": 0.1}, "score_type": "probabilities"}
    ]
    with serving(monkeypatch, runtime) as (url, _):
        with openai.OpenAI(base_url=url + "/v1", api_key="local-not-used", max_retries=0) as client:
            listing = client.models.list()
            assert listing.object == "list"
            assert [row.id for row in listing.data] == ["test/guard"]
            model = listing.data[0].id
            for options in ({"stream": True}, {"temperature": 0}, {"n": 2}, {"tools": []}):
                with pytest.raises(openai.BadRequestError):
                    client.chat.completions.create(model=model, messages=USER, **options)
            with pytest.raises(openai.NotFoundError):
                client.chat.completions.create(model="not-loaded", messages=USER)
            runtime.predict.assert_not_called()
            runtime.predict.side_effect = [InputRejected(), runtime.predict.return_value]
            with pytest.raises(openai.BadRequestError):
                client.chat.completions.create(model=model, messages=inputs)
            result = client.chat.completions.create(model=model, messages=inputs, n=1, stream=False)
            assert json.loads(result.choices[0].message.content) == runtime.predict.return_value[0]
            assert result.choices[0].finish_reason == "stop"
            assert result.usage is None
            assert result.model == model and result.object == "chat.completion"
            assert result.choices[0].message.role == "assistant"
            assert runtime.predict.call_count == 2
            runtime.predict.assert_called_with([inputs])
            runtime.predict.side_effect = None
            assert request(url, "/infer", {"messages": inputs}) == (
                200,
                {"outputs": runtime.predict.return_value},
            )
    runtime.close.assert_called_once()


def test_openai_sdk_fatal_failure_is_safe_and_shared_with_infer(monkeypatch):
    runtime = Mock(spec=["predict", "close"])
    runtime.predict.side_effect = RuntimeError("private model fault")
    with serving(monkeypatch, runtime) as (url, _):
        with openai.OpenAI(base_url=url + "/v1", api_key="local-not-used", max_retries=0) as client:
            for expected in (500, 503):
                with pytest.raises(openai.APIStatusError) as caught:
                    client.chat.completions.create(model="test/guard", messages=USER)
                assert caught.value.status_code == expected
                assert "private" not in str(caught.value)
            assert request(url, "/infer", {"inputs": ["text"]})[0] == 503
            runtime.predict.assert_called_once()
    runtime.close.assert_called_once()
