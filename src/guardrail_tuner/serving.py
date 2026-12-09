"""Bounded HTTP serving for a single loaded inference runtime."""

import asyncio
import json
import math
from collections import Counter, OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

MAX_BODY_BYTES = 1_000_000
MAX_INPUTS = 128


class InvalidInput(ValueError):
    pass


def _valid_messages(value: Any) -> bool:
    if not isinstance(value, list) or not 1 <= len(value) <= 2:
        return False
    if not all(
        isinstance(message, dict)
        and set(message) == {"role", "content"}
        and isinstance(message["content"], str)
        for message in value
    ):
        return False
    return tuple(message["role"] for message in value) in (
        ("user",),
        ("assistant",),
        ("user", "assistant"),
    )


def parse_inputs(body: Any, allow_messages: bool) -> list[Any]:
    if not isinstance(body, dict):
        raise InvalidInput
    if allow_messages and set(body) == {"messages"}:
        messages = body["messages"]
        if not _valid_messages(messages):
            raise InvalidInput
        return [messages]
    inputs = body.get("inputs")
    if (
        (allow_messages and set(body) != {"inputs"})
        or not isinstance(inputs, list)
        or not 0 < len(inputs) <= MAX_INPUTS
        or not all(
            (isinstance(item, str) and (allow_messages or bool(item.strip())))
            or (allow_messages and _valid_messages(item))
            for item in inputs
        )
    ):
        raise InvalidInput
    return inputs


def create_app(
    load: Callable[[], Any],
    *,
    allow_messages: bool = False,
    queue_size: int = 8,
    timeout: float = 30,
    warmup_text: str | None = None,
) -> Any:
    try:
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse, PlainTextResponse
        from starlette.requests import ClientDisconnect
    except ImportError as exc:
        raise ValueError("Install the serve extra to start the HTTP server") from exc

    if queue_size < 1:
        raise ValueError("Queue size must be positive")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Request timeout must be a positive finite number")
    if warmup_text is not None and not warmup_text.strip():
        raise ValueError("Warm-up text must not be empty")

    pending: OrderedDict[asyncio.Future[Any], tuple[list[Any], float, float]] = OrderedDict()
    wake_worker = asyncio.Event()
    stopping = False
    ready = False
    failed = False
    rules: dict[str, Any] | None = None
    status_counts: Counter[int] = Counter()
    timed_count = 0
    queue_seconds = inference_seconds = 0.0

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> Any:
        nonlocal ready, failed, rules, timed_count, queue_seconds, inference_seconds, stopping
        loop = asyncio.get_running_loop()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="guardrail-inference")
        runtime = None

        def rule_report() -> Any:
            getter = getattr(runtime, "rule_report", None)
            return getter() if callable(getter) else None

        async def consume(predict: Callable[[list[Any]], Any]) -> None:
            nonlocal ready, failed, rules, timed_count, queue_seconds, inference_seconds
            while pending or not stopping:
                if not pending:
                    wake_worker.clear()
                    await wake_worker.wait()
                    continue
                future, (inputs, enqueued, deadline) = pending.popitem(last=False)
                if future.done():
                    continue
                if loop.time() >= deadline:
                    future.set_result((504, {"error": "Request deadline exceeded"}))
                    continue
                if not ready:
                    future.set_result((503, {"error": "Inference unavailable"}))
                    continue
                start = loop.time()
                queue_seconds += start - enqueued
                try:
                    outputs = await loop.run_in_executor(executor, predict, inputs)
                    rules = await loop.run_in_executor(executor, rule_report)
                    result = (200, {"outputs": outputs})
                except Exception:
                    ready = False
                    failed = True
                    result = (500, {"error": "Inference failed"})
                finally:
                    inference_seconds += loop.time() - start
                    timed_count += 1
                if not future.done():
                    future.set_result(result)

        worker = None
        try:
            try:
                runtime = await loop.run_in_executor(executor, load)
                if warmup_text is not None:
                    await loop.run_in_executor(executor, runtime.predict, [warmup_text])
                rules = await loop.run_in_executor(executor, rule_report)
            except Exception:
                raise RuntimeError("Inference runtime failed to initialize") from None
            ready = True
            failed = False
            stopping = False
            worker = asyncio.create_task(consume(runtime.predict))
            yield
        finally:
            ready = False
            if worker is not None:
                stopping = True
                wake_worker.set()
                await worker
            close = getattr(runtime, "close", None)
            try:
                if callable(close):
                    await loop.run_in_executor(executor, close)
            finally:
                executor.shutdown()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    async def read_inputs(request: Request) -> list[Any]:
        content = bytearray()
        try:
            async for chunk in request.stream():
                if len(content) + len(chunk) > MAX_BODY_BYTES:
                    raise InvalidInput
                content.extend(chunk)
            return parse_inputs(json.loads(content), allow_messages)
        except (ValueError, RecursionError, ClientDisconnect):
            raise InvalidInput from None

    def respond(status: int, payload: dict[str, Any]) -> JSONResponse:
        status_counts[status] += 1
        return JSONResponse(payload, status_code=status)

    @app.post("/infer")
    async def infer(request: Request) -> JSONResponse:
        if not ready:
            return respond(503, {"error": "Inference unavailable"})
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        try:
            inputs = await asyncio.wait_for(read_inputs(request), timeout=timeout)
        except InvalidInput:
            return respond(400, {"error": "Invalid inference request"})
        except asyncio.TimeoutError:
            return respond(504, {"error": "Request deadline exceeded"})
        if not ready:
            return respond(503, {"error": "Inference unavailable"})
        if len(pending) >= queue_size:
            return respond(503, {"error": "Inference queue is full"})
        future = loop.create_future()
        pending[future] = (inputs, loop.time(), deadline)
        wake_worker.set()
        try:
            status, result = await asyncio.wait_for(future, timeout=deadline - loop.time())
        except asyncio.TimeoutError:
            return respond(504, {"error": "Request deadline exceeded"})
        finally:
            pending.pop(future, None)
        return respond(status, result)

    @app.get("/livez")
    async def live() -> JSONResponse:
        return JSONResponse({"live": not failed}, status_code=503 if failed else 200)

    @app.get("/readyz")
    async def readiness() -> JSONResponse:
        payload = {"ready": ready, **({"rules": rules} if ready and rules is not None else {})}
        return JSONResponse(payload, status_code=200 if ready else 503)

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        counters = [
            "# TYPE guardrail_inference_requests_total counter",
            *(
                f'guardrail_inference_requests_total{{status="{status}"}} {count}'
                for status, count in sorted(status_counts.items())
            ),
            "# TYPE guardrail_inference_queue_depth gauge",
            f"guardrail_inference_queue_depth {len(pending)}",
            "# TYPE guardrail_inference_executions_total counter",
            f"guardrail_inference_executions_total {timed_count}",
            "# TYPE guardrail_inference_queue_seconds_total counter",
            f"guardrail_inference_queue_seconds_total {queue_seconds}",
            "# TYPE guardrail_inference_seconds_total counter",
            f"guardrail_inference_seconds_total {inference_seconds}",
        ]
        return PlainTextResponse("\n".join(counters) + "\n")

    return app


def serve_http(
    load: Callable[[], Any],
    port: int,
    *,
    allow_messages: bool = False,
    host: str = "127.0.0.1",
    queue_size: int = 8,
    timeout: float = 30,
    warmup_text: str | None = None,
) -> None:
    try:
        import uvicorn
    except ImportError as exc:
        raise ValueError("Install the serve extra to start the HTTP server") from exc

    app = create_app(
        load,
        allow_messages=allow_messages,
        queue_size=queue_size,
        timeout=timeout,
        warmup_text=warmup_text,
    )
    uvicorn.run(app, host=host, port=port, access_log=False)
