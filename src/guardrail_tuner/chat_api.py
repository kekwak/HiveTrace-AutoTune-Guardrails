"""A limited Chat Completions wire format; no model or tokenizer dependencies."""

import json
import time
import uuid
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler
from typing import Any

MAX_BODY_BYTES = 1_000_000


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
        predict: Callable[[list[Any]], list[dict[str, Any]]],
        model_id: str,
        enabled: bool,
        messages: Callable[[Any], Any],
        response: Callable[[Any], Any],
        failure: Callable[[Exception], None],
    ) -> None:
        self.predict = predict
        self.model_id = model_id
        self.enabled = enabled
        self.messages = messages
        self.response = response
        self.failure = failure
        self.created = int(time.time())
        self.unavailable = False

    def route(self, method: str, path: str) -> None:
        routes = {"/infer": "POST"}
        if self.enabled:
            routes.update({"/v1/chat/completions": "POST", "/v1/models": "GET"})
        if path not in routes:
            raise APIError(404, "not_found", "Endpoint is not available for this configuration.")
        if routes[path] != method:
            raise APIError(405, "method_not_allowed", "HTTP method is not supported.")

    def _messages(self, value: Any) -> Any:
        # Transport shape only; model-specific selection remains in the native preparer.
        if not isinstance(value, list):
            raise invalid_request()
        try:
            return self.messages(value)
        except (ValueError, TypeError):
            raise invalid_request() from None

    def _predict(self, inputs: list[Any], *, chat: bool) -> list[dict[str, Any]]:
        if self.unavailable:
            raise APIError(503, "runtime_unavailable", "Model runtime is unavailable.")
        try:
            outputs = self.predict(inputs)
            if not isinstance(outputs, list) or len(outputs) != len(inputs):
                raise ValueError("Invalid native response count")
            if chat:
                outputs = [self.response(row) for row in outputs]
            json.dumps(outputs, allow_nan=False)
            return outputs
        except InputRejected:
            raise
        except Exception as error:
            self.unavailable = True
            try:
                self.failure(error)
            except Exception:
                pass  # Diagnostic/cleanup failures must not expose or replace the primary error.
            raise APIError(500, "inference_failed", "Native inference failed.") from None

    def dispatch(self, method: str, path: str, body: Any = None) -> dict[str, Any]:
        self.route(method, path)
        if path == "/v1/models":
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
        if not isinstance(body, dict):
            raise invalid_request()
        if path == "/infer":
            if set(body) == {"messages"}:
                inputs = [self._messages(body["messages"])]
            elif set(body) == {"inputs"}:
                inputs = body["inputs"]
                if not isinstance(inputs, list) or not inputs:
                    raise invalid_request()
                for item in inputs:
                    if not isinstance(item, str):
                        self._messages(item)
            else:
                raise invalid_request()
            return {"outputs": self._predict(inputs, chat=False)}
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
        inputs = [self._messages(body["messages"])]
        result = self._predict(inputs, chat=True)[0]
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
                        "content": json.dumps(result, ensure_ascii=False),
                    },
                    "finish_reason": "stop",
                    "logprobs": None,
                }
            ],
        }


def handler_for(api: ChatAPI) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _handle(self) -> None:
            try:
                api.route(self.command, self.path)
                body = None
                if self.command == "POST":
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                    except ValueError:
                        raise invalid_request() from None
                    if length > MAX_BODY_BYTES:
                        raise APIError(413, "request_too_large", "Request body exceeds 1 MB.")
                    if length <= 0 or self.headers.get("Transfer-Encoding") is not None:
                        raise invalid_request()

                    def reject_constant(value: str) -> Any:
                        raise ValueError("Nonfinite JSON constant")

                    try:
                        body = json.loads(self.rfile.read(length), parse_constant=reject_constant)
                    except (ValueError, UnicodeError, RecursionError, OSError):
                        raise invalid_request() from None
                answer = api.dispatch(self.command, self.path, body)
                status = 200
            except APIError as error:
                status, answer = error.status, error.body
            payload = json.dumps(answer, ensure_ascii=False, allow_nan=False).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        do_GET = do_POST = do_HEAD = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = _handle
        do_TRACE = do_CONNECT = _handle

        def __getattr__(self, name: str) -> Any:
            if name.startswith("do_"):
                return self._handle
            raise AttributeError(name)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return Handler
