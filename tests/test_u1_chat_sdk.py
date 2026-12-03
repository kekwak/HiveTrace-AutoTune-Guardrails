"""Executed with pinned OpenAI SDK in a separate development environment."""

import json
from unittest.mock import Mock

import pytest
from test_u1_chat_api import USER, serving

openai = pytest.importorskip("openai", reason="Run the isolated OpenAI SDK integration step")


def test_openai_sdk_models_chat_errors_and_recovery(monkeypatch):
    runtime = Mock()
    runtime.predict.return_value = [
        {"label": "SAFE", "scores": {"SAFE": 0.9, "INJECTION": 0.1}, "score_type": "probabilities"}
    ]
    with serving(monkeypatch, runtime) as (url, _):
        with openai.OpenAI(base_url=url + "/v1", api_key="local-not-used", max_retries=0) as client:
            model = client.models.list().data[0].id
            for options in ({"stream": True}, {"temperature": 0}, {"n": 2}):
                with pytest.raises(openai.BadRequestError):
                    client.chat.completions.create(model=model, messages=USER, **options)
            with pytest.raises(openai.NotFoundError):
                client.chat.completions.create(model="not-loaded", messages=USER)
            result = client.chat.completions.create(model=model, messages=USER, n=1, stream=False)
            assert json.loads(result.choices[0].message.content) == runtime.predict.return_value[0]
            assert result.choices[0].finish_reason == "stop"
            assert result.usage is None
            runtime.predict.assert_called_once_with([USER])
    runtime.close.assert_called_once()
