"""A limited Chat Completions wire format; no model or tokenizer dependencies."""

import json
import time
import uuid
from collections.abc import Callable
from typing import Any


class APIError(ValueError):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.body = {
            "error": {
                "message": message,
                "type": "server_error" if status >= 500 else "invalid_request_error",
                "param": None,
                "code": code,
            }
        }


class InputRejected(APIError):
    def __init__(self) -> None:
        super().__init__(
            400,
            "unsupported_input",
            "Input is unsupported by this model or exceeds its input limit.",
        )


def invalid_request() -> APIError:
    return APIError(400, "invalid_request", "Invalid or unsupported request fields or messages.")


class ChatAPI:
    def __init__(
        self,
        *,
        model_id: str,
        messages: Callable[[Any], Any],
        response: Callable[[Any], Any],
    ) -> None:
        self.model_id = model_id
        self.messages = messages
        self.response = response
        self.created = int(time.time())

    def _messages(self, value: Any) -> Any:
        # Transport shape only; model-specific selection remains in the native preparer.
        if not isinstance(value, list):
            raise invalid_request()
        try:
            return self.messages(value)
        except (ValueError, TypeError):
            raise invalid_request() from None

    def models(self) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": self.model_id,
                    "object": "model",
                    "created": self.created,
                    "owned_by": "local",
                }
            ],
        }

    def parse(self, body: Any) -> list[Any]:
        if not isinstance(body, dict):
            raise invalid_request()
        if not {"model", "messages"} <= body.keys() or set(body) - {
            "model",
            "messages",
            "n",
            "stream",
        }:
            raise invalid_request()
        if not isinstance(body["model"], str):
            raise invalid_request()
        if body["model"] != self.model_id:
            raise APIError(404, "model_not_found", "Requested model is not served by this process.")
        if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
            raise invalid_request()
        if body.get("stream", False) is not False:
            raise invalid_request()
        return [self._messages(body["messages"])]

    def completion(self, outputs: list[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(outputs, list) or len(outputs) != 1:
            raise ValueError("Expected one native response")
        result = self.response(outputs[0])
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(result, allow_nan=False),
                    },
                    "finish_reason": "stop",
                    "logprobs": None,
                }
            ],
        }
