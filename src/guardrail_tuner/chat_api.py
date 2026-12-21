"""Native verdicts in classification, text and chat response envelopes."""

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

MAX_INPUTS = 128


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


@dataclass(frozen=True, kw_only=True)
class ChatAPI:
    model_id: str
    messages: Callable[[Any], Any]
    response: Callable[[Any], Any]
    kind: Literal["chat", "text", "classify"] = "chat"
    created: int = field(default_factory=lambda: int(time.time()))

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
        key = {"chat": "messages", "text": "prompt", "classify": "input"}[self.kind]
        allowed = {"model", key}
        if self.kind != "classify":
            allowed.update(("n", "stream"))
            if "model" not in body:
                raise invalid_request()
        if key not in body or set(body) - allowed:
            raise invalid_request()
        model = body.get("model", self.model_id)
        if not isinstance(model, str):
            raise invalid_request()
        if model != self.model_id:
            raise APIError(404, "model_not_found", "Requested model is not served by this process.")
        if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
            raise invalid_request()
        if body.get("stream", False) is not False:
            raise invalid_request()
        if self.kind == "chat":
            return [self._messages(body[key])]
        value = body[key]
        texts = [value] if isinstance(value, str) else value
        if (
            not isinstance(texts, list)
            or not 0 < len(texts) <= MAX_INPUTS
            or not all(isinstance(item, str) and item.strip() for item in texts)
        ):
            raise invalid_request()
        return texts

    def completion(self, outputs: list[dict[str, Any]]) -> dict[str, Any]:
        if (
            not isinstance(outputs, list)
            or not outputs
            or (self.kind == "chat" and len(outputs) != 1)
        ):
            raise ValueError("Unexpected native response count")
        results = [self.response(output) for output in outputs]
        prefix = {"classify": "classify-", "text": "cmpl-", "chat": "chatcmpl-"}[self.kind]
        envelope = {
            "id": prefix + uuid.uuid4().hex,
            "created": int(time.time()),
            "model": self.model_id,
        }
        if self.kind == "classify":
            return {
                **envelope,
                "object": "list",
                "data": [{"index": i, **result} for i, result in enumerate(results)],
            }
        choices = []
        for index, result in enumerate(results):
            content = json.dumps(result, allow_nan=False)
            choice: dict[str, Any] = {"index": index, "finish_reason": "stop", "logprobs": None}
            if self.kind == "chat":
                choice["message"] = {"role": "assistant", "content": content}
            else:
                choice["text"] = content
            choices.append(choice)
        return {
            **envelope,
            "object": "chat.completion" if self.kind == "chat" else "text_completion",
            "choices": choices,
        }
