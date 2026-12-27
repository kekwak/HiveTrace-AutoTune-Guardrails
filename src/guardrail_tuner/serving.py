"""Bounded HTTP serving for a single loaded inference runtime."""

import asyncio
import json
import logging
import math
import os
import queue
import signal
import sys
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import replace
from typing import Any, TextIO

from . import progress
from .chat_api import MAX_INPUTS, APIError, ChatAPI, InputRejected, invalid_request
from .jsonl_process import OperationDiagnostics, WorkerDeadlineExceeded, check_worker_stall
from .resources import module
from .serve_process import WorkerControl

MAX_BODY_BYTES = 1_000_000
SEND_GRACE = 5
SHUTDOWN_GRACE = 10


def _http_protocol() -> type[asyncio.Protocol]:
    from uvicorn.protocols.http.h11_impl import H11Protocol

    class BoundedH11Protocol(H11Protocol):
        # A pipelined response can block before ASGI response.start. In that
        # case Uvicorn's own error response would wait on the same paused socket.
        _abort: asyncio.TimerHandle | None = None

        def pause_writing(self) -> None:
            super().pause_writing()
            if self._abort is None:
                self._abort = self.loop.call_later(SEND_GRACE, self.transport.abort)

        def resume_writing(self) -> None:
            self._cancel_abort()
            super().resume_writing()

        def connection_lost(self, exc: Exception | None) -> None:
            self._cancel_abort()
            super().connection_lost(exc)

        def _cancel_abort(self) -> None:
            if self._abort is not None:
                self._abort.cancel()
                self._abort = None

    return BoundedH11Protocol


class _BoundedSend:
    """Bound ASGI backpressure, not downstream delivery or header reception."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        deadline = None

        async def bounded(message: Any) -> None:
            nonlocal deadline
            if deadline is None:
                deadline = time.monotonic() + SEND_GRACE
            await asyncio.wait_for(send(message), deadline - time.monotonic())

        try:
            await self.app(scope, receive, bounded)
        except asyncio.TimeoutError:
            if deadline is None:
                raise
            # Do not try to send another response on a blocked connection.
            return


class InvalidInput(ValueError):
    pass


class ServeError(ValueError):
    """Public server diagnostic, never derived from model output or request data."""

    def __init__(self, message: str, *, reported: bool = False) -> None:
        super().__init__(message)
        self.reported = reported


class _DiagnosticWriter:
    """Best-effort stderr output, isolated from HTTP deadlines and process exit."""

    def __init__(self) -> None:
        self._jobs: queue.Queue[tuple[str, TextIO] | None] = queue.Queue(maxsize=8)
        self._closed = False
        self._finished: Future[None] = Future()
        self._thread = threading.Thread(target=self._work, daemon=True)
        try:
            self._thread.start()
        except RuntimeError:
            self._closed = True
            self._finished.set_result(None)

    def write(self, message: str) -> None:
        if not self._closed:
            with suppress(queue.Full):
                self._jobs.put_nowait((message, sys.stderr))

    def _work(self) -> None:
        try:
            while (job := self._jobs.get()) is not None:
                message, stream = job
                try:
                    line = message + "\n"
                    if stream is sys.__stderr__:
                        # A full pipe may block this daemon indefinitely. Never
                        # hold the buffered stream lock needed by Python at exit.
                        os.write(stream.fileno(), line.encode("utf-8", errors="backslashreplace"))
                    else:
                        stream.write(line)
                        stream.flush()
                except Exception:
                    pass
        finally:
            self._finished.set_result(None)

    def stop(self) -> None:
        if not self._closed:
            self._closed = True
            # Make room for the sentinel without waiting for a stalled writer.
            if self._jobs.full():
                with suppress(queue.Empty):
                    self._jobs.get_nowait()
            self._jobs.put_nowait(None)

    async def close(self) -> None:
        self.stop()
        # Give healthy sinks a short asynchronous flush window, never join a
        # thread that may be blocked in arbitrary stderr.write/flush code.
        await asyncio.wait([asyncio.wrap_future(self._finished)], timeout=0.1)

    def close_sync(self) -> None:
        self.stop()
        if self._thread.ident is not None:
            self._thread.join(timeout=0.1)


@contextmanager
def _server_logging() -> Iterator[_DiagnosticWriter]:
    """Keep Uvicorn startup and shutdown off stderr as well as request diagnostics."""
    writer = _DiagnosticWriter()

    class Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            writer.write(self.format(record))

    handler = Handler()
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    session = progress._active
    if session and session.quiet:
        handler.setLevel(logging.WARNING)
    previous = {}
    try:
        # Config(access_log=False) also mutates uvicorn.access with log_config=None.
        for name in ("uvicorn", "uvicorn.error", "uvicorn.asgi", "uvicorn.access"):
            logger = logging.getLogger(name)
            previous[logger] = logger.handlers, logger.level, logger.propagate
            logger.handlers = [handler] if name != "uvicorn.access" else []
            logger.setLevel(logging.INFO)
            logger.propagate = False
        yield writer
    finally:
        for logger, (handlers, level, propagate) in previous.items():
            logger.handlers, logger.propagate = handlers, propagate
            logger.setLevel(level)
        handler.close()
        writer.close_sync()


class _ServeOperation(OperationDiagnostics):
    worker_operation: int | None = None

    def __init__(self, operation: int = 0) -> None:
        super().__init__(operation)
        # The shared clock belongs exclusively to the single active worker.
        self.session = progress._active
        self.limit = self.session.limit if self.session else None

    def stalled(self, deadline: float) -> bool:
        return (
            self.worker_operation is None
            and self.limit is not None
            and self.observed + self.limit < deadline
            and time.monotonic() >= self.observed + self.limit
        )

    async def wait_http(self, future: asyncio.Future[Any], deadline: float) -> bool:
        reminder = 30
        warned = False
        observed = self.observed
        while True:
            now = time.monotonic()
            if now >= deadline or self.stalled(deadline):
                return False
            if future.done():
                return True
            until = deadline
            if self.worker_operation is None and self.session is not None:
                if self.limit is not None:
                    until = min(until, self.observed + self.limit)
                if self.observed != observed:
                    observed, reminder, warned = self.observed, 30, False
                age = int(now - observed)
                if age >= reminder:
                    warning = age >= 120 and not warned
                    prefix = "Warning: " if warning else ""
                    message = f"{prefix}HTTP {self.operation} {self.phase}: no progress for {age}s"
                    self.session.emit(message, warning=warning)
                    warned |= warning
                    reminder = age + 30
                until = min(until, observed + reminder)
            await asyncio.wait([future], timeout=until - now)

    def dispatch(self, control: WorkerControl, phase: str) -> None:
        self.worker_operation = control.runner.operation + 1 if control.runner is not None else 1
        self.stage(phase)


async def _supervise(control: WorkerControl, fn: Callable[[], Any], deadline: float) -> Any:
    """Cover the entire call, including time before the JSONL runner is attached."""
    if progress.remaining_stall() is None:
        return await control.call(fn, deadline)
    task = asyncio.create_task(control.call(fn, deadline))
    try:
        while not task.done():
            check_worker_stall(deadline)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise WorkerDeadlineExceeded
            stall = progress.remaining_stall()
            if stall is not None:
                remaining = min(remaining, stall)
            await asyncio.wait([task], timeout=remaining)
        check_worker_stall(deadline)
        if time.monotonic() >= deadline:
            raise WorkerDeadlineExceeded
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        elif not task.cancelled():
            task.exception()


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
    load: Callable[[WorkerControl], Any],
    *,
    allow_messages: bool = False,
    chat: ChatAPI | None = None,
    queue_size: int = 8,
    timeout: float = 30,
    inference_timeout: float = 30,
    load_timeout: float = 600,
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
    for name, value in (
        ("Request", timeout),
        ("Inference", inference_timeout),
        ("Load", load_timeout),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ServeError(f"{name} timeout must be a positive finite number")
    if warmup_text is not None and not warmup_text.strip():
        raise ValueError("Warm-up text must not be empty")

    pending: OrderedDict[
        asyncio.Future[Any], tuple[list[Any], float, float, ChatAPI | None, _ServeOperation]
    ] = OrderedDict()
    readers: set[asyncio.Task[list[Any]]] = set()
    wake_worker = asyncio.Event()
    stopping = False
    ready = False
    failed = False
    rules: dict[str, Any] | None = None
    status_counts: Counter[int] = Counter()
    timed_count = 0
    queue_seconds = inference_seconds = 0.0
    operation = 0
    diagnostic_writer: _DiagnosticWriter | None = None
    events = module("cli_events")

    def report_native_failure(error: Exception) -> None:
        if diagnostic_writer is not None and isinstance(error, events.NativeFailure):
            record = events.sanitize(error.record)
            if record and record["kind"] == "error":
                diagnostic_writer.write("U1_DIAGNOSTIC " + json.dumps(record, allow_nan=False))

    def report_timeout(
        scope: str, diagnostic: _ServeOperation, stall: progress.StallTimeout | None = None
    ) -> None:
        record = {"kind": "timeout", "scope": scope, **diagnostic.snapshot()}
        if stall is not None:
            record.update(
                code="stall_timeout",
                last_stage=stall.phase,
                stalled_seconds=stall.elapsed,
                limit_seconds=stall.limit,
                action="Check the last stage or increase --stall-timeout for long operations.",
            )
        else:
            record["limit_seconds"] = {
                "startup": load_timeout,
                "worker": inference_timeout,
                "http": timeout,
            }[scope]
            record["action"] = "Check the last stage and the deadline for this operation."
        if diagnostic.worker_operation is not None:
            control = app.state.control
            runner = control.runner if control is not None else None
            record["worker"] = (
                runner.diagnostics.snapshot(diagnostic.worker_operation)
                if runner is not None
                else {"phase": "unknown"}
            )
        if diagnostic_writer is not None:
            diagnostic_writer.write("U1_DIAGNOSTIC " + json.dumps(record, allow_nan=False))

    def drain(force: bool = False) -> None:
        """Reject undispatched work; only a forced exit interrupts the active request."""
        nonlocal ready, stopping
        if force and app.state.control is not None:
            app.state.control.force_requested.set()
        ready = False
        stopping = True
        wake_worker.set()
        for reader in readers:
            reader.cancel()
        if force and app.state.active is not None:
            active, completion = app.state.active
            if not active.done():
                active.set_result((503, {"error": "Inference unavailable"}))
            if not completion.done():
                completion.set_result(None)
        while pending:
            waiting, _ = pending.popitem(last=False)
            if not waiting.done():
                waiting.set_result((503, {"error": "Inference unavailable"}))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        nonlocal ready, failed, rules, timed_count, queue_seconds, inference_seconds, stopping
        nonlocal diagnostic_writer
        control = WorkerControl()
        # Reserve the writer before model loading can exhaust the thread quota.
        diagnostic_writer = app.state.server_writer or _DiagnosticWriter()
        app.state.control = control
        startup_diagnostic = _ServeOperation()
        startup_diagnostic.dispatch(control, "load")
        runtime: Any = None
        cleanup: asyncio.Future[None] | None = None
        stop_by = 0.0

        def worker_exited() -> bool:
            return control.runner is not None and control.runner.process.poll() is not None

        def shutdown_result(completion: asyncio.Future[None]) -> None:
            # Also retrieve errors that arrive after the shutdown wait has expired.
            try:
                completion.result()
            except BaseException as error:
                if not app.state.failure:
                    app.state.failure = f"Worker shutdown failed: {type(error).__name__}"

        def stop() -> None:
            nonlocal cleanup, stop_by, failed
            if cleanup is not None:
                return
            stop_by = time.monotonic() + SHUTDOWN_GRACE
            drain()
            if control.runner is not None:
                control.runner.diagnostics.finish()
            # Draining disables health polls. Check once before we stop the worker ourselves.
            failed = failed or worker_exited()
            if failed and not app.state.failure:
                app.state.failure = "Inference worker failed"
            cleanup = control.stop(runtime, deadline=stop_by)
            cleanup.add_done_callback(shutdown_result)

        def rule_report() -> Any:
            getter = getattr(runtime, "rule_report", None)
            return getter() if callable(getter) else None

        def refresh_health() -> None:
            if ready and worker_exited():
                stop()

        app.state.refresh_health = refresh_health

        def initialize() -> Any:
            nonlocal runtime
            runtime = load(control)
            if warmup_text is not None:
                if stopping or app.state.exit_requested or time.monotonic() >= control.deadline:
                    raise WorkerDeadlineExceeded
                progress.check_stall()
                progress.stage("warmup")
                startup_diagnostic.dispatch(control, "warmup")
                runtime.predict([warmup_text])
            return rule_report()

        async def consume() -> None:
            nonlocal failed, rules, timed_count, queue_seconds, inference_seconds
            while not stopping:
                if not pending:
                    wake_worker.clear()
                    # Reap an idle worker's group even without external health probes.
                    try:
                        await asyncio.wait_for(wake_worker.wait(), 1 if control.runner else None)
                    except asyncio.TimeoutError:
                        refresh_health()
                    continue
                future, (inputs, enqueued, deadline, api, diagnostic) = pending.popitem(last=False)
                if future.done():
                    continue
                start = time.monotonic()
                if start >= deadline or diagnostic.stalled(deadline):
                    future.set_result((504, {"error": "Request deadline exceeded"}))
                    continue
                if not ready or app.state.exit_requested:
                    future.set_result((503, {"error": "Inference unavailable"}))
                    continue
                queue_seconds += start - enqueued
                model_deadline = start + inference_timeout
                completion = asyncio.get_running_loop().create_future()
                app.state.active = (future, completion)
                diagnostic.dispatch(control, "worker")
                progress.stage("request")
                try:

                    def predict() -> tuple[dict[str, Any], Any]:
                        outputs = runtime.predict(inputs)
                        if api and (not isinstance(outputs, list) or len(outputs) != len(inputs)):
                            raise ValueError("Native response count differs from input count")
                        payload = api.completion(outputs) if api else {"outputs": outputs}
                        return payload, rule_report()

                    payload, rules = await _supervise(control, predict, model_deadline)
                    result = (200, payload)
                except InputRejected as error:
                    result = (
                        error.status,
                        error.body if api else {"error": "Invalid inference request"},
                    )
                except (WorkerDeadlineExceeded, progress.StallTimeout) as error:
                    stall = error if isinstance(error, progress.StallTimeout) else None
                    report_timeout("worker", diagnostic, stall)
                    failed = True
                    if not future.done():
                        future.set_result((504, {"error": "Inference deadline exceeded"}))
                    # A cancelled/expired HTTP future does not cancel model supervision.
                    app.state.failure = (
                        f"Inference stall_timeout: {stall}"
                        if stall
                        else "Inference deadline exceeded"
                    )
                    try:
                        stop()
                    finally:
                        app.state.request_exit()
                    return
                except Exception as error:
                    report_native_failure(error)
                    failed = True
                    stop()
                    result = (500, {"error": "Inference failed"})
                finally:
                    progress.idle()
                    if not completion.done():
                        completion.set_result(None)
                    app.state.active = None
                    inference_seconds += time.monotonic() - start
                    timed_count += 1
                if not future.done():
                    future.set_result(result)

        worker = None
        try:
            progress.stage("worker_start")
            startup = asyncio.create_task(
                _supervise(control, initialize, time.monotonic() + load_timeout)
            )
            app.state.startup = startup
            try:
                if app.state.exit_requested:
                    startup.cancel()
                rules = await startup
            except asyncio.CancelledError:
                if not app.state.exit_requested:
                    raise
                app.state.failure = "Model startup interrupted by shutdown"
                raise RuntimeError(app.state.failure) from None
            except (WorkerDeadlineExceeded, progress.StallTimeout) as error:
                stall = error if isinstance(error, progress.StallTimeout) else None
                report_timeout("startup", startup_diagnostic, stall)
                app.state.failure = (
                    f"Model startup stall_timeout: {stall}"
                    if stall
                    else "Model startup deadline exceeded"
                )
                raise RuntimeError(app.state.failure) from None
            except Exception as error:
                report_native_failure(error)
                app.state.failure = "Inference runtime failed to initialize"
                raise RuntimeError(app.state.failure) from None
            finally:
                app.state.startup = None
            progress.idle()
            progress.quiet_requests()
            ready = True
            failed = False
            stopping = False
            worker = asyncio.create_task(consume())
            yield
        finally:
            stop()
            if worker is not None:
                worker.cancel()
                with suppress(asyncio.CancelledError):
                    await worker
            assert cleanup is not None
            done, _ = await asyncio.wait([cleanup], timeout=max(0, stop_by - time.monotonic()))
            if done:
                shutdown_result(cleanup)
            if (not done or time.monotonic() >= stop_by) and not app.state.failure:
                app.state.failure = "Worker shutdown deadline exceeded"
            if app.state.server_writer is None:
                await diagnostic_writer.close()
        if failed and not app.state.failure:
            app.state.failure = "Inference worker failed"
        app.state.shutdown_complete = True

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.shutdown_complete = False
    app.state.server_writer = None
    app.add_middleware(_BoundedSend)
    app.state.failure = None
    app.state.control = None
    app.state.active = None
    app.state.drain = drain
    app.state.startup = None
    app.state.exit_requested = False
    app.state.request_exit = lambda: None
    app.state.refresh_health = lambda: None

    async def read_inputs(
        request: Request, api: ChatAPI | None, diagnostic: _ServeOperation, deadline: float
    ) -> list[Any]:
        content = bytearray()
        try:
            if api and int(request.headers.get("content-length", "0")) > MAX_BODY_BYTES:
                raise APIError(413, "request_too_large", "Request body exceeds 1 MB.")
            async for chunk in request.stream():
                if time.monotonic() >= deadline or diagnostic.stalled(deadline):
                    raise InvalidInput  # The waiting dispatcher reports the earlier deadline.
                if len(content) + len(chunk) > MAX_BODY_BYTES:
                    if api:
                        raise APIError(413, "request_too_large", "Request body exceeds 1 MB.")
                    raise InvalidInput
                content.extend(chunk)
                if chunk:
                    diagnostic.stage("http_read")
            body = json.loads(content)
            inputs = api.parse(body) if api else parse_inputs(body, allow_messages)
            # Reject isolated surrogate escapes before sending JSON to the native worker.
            for item in inputs:
                if isinstance(item, str):
                    item.encode("utf-8")
                else:
                    for message in item:
                        message["content"].encode("utf-8")
            return inputs
        except APIError:
            raise
        except (ValueError, RecursionError, ClientDisconnect):
            raise InvalidInput from None

    async def dispatch(request: Request, api: ChatAPI | None) -> JSONResponse:
        nonlocal operation
        deadline = time.monotonic() + timeout
        operation += 1
        diagnostic = _ServeOperation(operation)
        diagnostic.stage("http_read")

        def respond(
            status: int, payload: dict[str, Any], deadline: float | None = None
        ) -> JSONResponse:
            if api and status >= 400 and isinstance(payload.get("error"), str):
                codes = {500: "inference_failed", 503: "runtime_unavailable", 504: "timeout"}
                payload = APIError(status, codes[status], payload["error"]).body
            response = JSONResponse(payload, status_code=status)
            if deadline is not None and time.monotonic() >= deadline:
                return http_expired()
            status_counts[status] += 1
            return response

        def http_expired() -> JSONResponse:
            stall = None
            if diagnostic.stalled(deadline):
                assert diagnostic.limit is not None
                stall = progress.StallTimeout(
                    diagnostic.phase, time.monotonic() - diagnostic.observed, diagnostic.limit
                )
            report_timeout("http", diagnostic, stall)
            return respond(504, {"error": "Request deadline exceeded"})

        if not ready or app.state.exit_requested:
            return respond(503, {"error": "Inference unavailable"})
        loop = asyncio.get_running_loop()
        reader = asyncio.create_task(read_inputs(request, api, diagnostic, deadline))
        readers.add(reader)
        try:
            if not await diagnostic.wait_http(reader, deadline):
                return http_expired()
            if stopping and reader.cancelled():
                return respond(503, {"error": "Inference unavailable"}, deadline)
            inputs = reader.result()
        except APIError as error:
            return respond(error.status, error.body, deadline)
        except InvalidInput:
            if api:
                return respond(400, invalid_request().body, deadline)
            return respond(400, {"error": "Invalid inference request"}, deadline)
        finally:
            readers.discard(reader)
            if not reader.done():
                reader.cancel()
                with suppress(asyncio.CancelledError):
                    await reader
            elif not reader.cancelled():
                reader.exception()  # Consume errors superseded by an earlier deadline.
        if time.monotonic() >= deadline:
            return http_expired()
        if not ready or app.state.exit_requested:
            return respond(503, {"error": "Inference unavailable"})
        if len(pending) >= queue_size:
            return respond(503, {"error": "Inference queue is full"})
        future = loop.create_future()
        diagnostic.stage("queue")
        pending[future] = (inputs, time.monotonic(), deadline, api, diagnostic)
        wake_worker.set()
        try:
            if not await diagnostic.wait_http(future, deadline):
                return http_expired()
            status, result = future.result()
        finally:
            pending.pop(future, None)
            future.cancel()
        return respond(status, result, deadline)

    @app.post("/infer")
    async def infer(request: Request) -> JSONResponse:
        return await dispatch(request, None)

    if chat is not None:
        from starlette.exceptions import HTTPException

        text_api = replace(chat, kind="text")
        classify_api = replace(chat, kind="classify")

        @app.exception_handler(HTTPException)
        async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
            path = request.url.path
            if exc.status_code == 404 or path.startswith("/v1/") or path == "/classify":
                if exc.status_code == 405:
                    error = APIError(405, "method_not_allowed", "HTTP method is not supported.")
                else:
                    error = APIError(exc.status_code, "not_found", "Endpoint is not available.")
                return JSONResponse(error.body, status_code=exc.status_code, headers=exc.headers)
            return JSONResponse(
                {"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers
            )

        @app.get("/v1/models")
        async def models() -> JSONResponse:
            assert chat is not None
            return JSONResponse(chat.models())

        @app.post("/v1/chat/completions")
        async def completions(request: Request) -> JSONResponse:
            return await dispatch(request, chat)

        @app.post("/v1/completions")
        async def text_completions(request: Request) -> JSONResponse:
            return await dispatch(request, text_api)

        @app.post("/classify")
        async def classify(request: Request) -> JSONResponse:
            return await dispatch(request, classify_api)

    @app.get("/livez")
    async def live() -> JSONResponse:
        app.state.refresh_health()
        return JSONResponse({"live": not failed}, status_code=503 if failed else 200)

    @app.get("/readyz")
    async def readiness() -> JSONResponse:
        app.state.refresh_health()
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
    load: Callable[[WorkerControl], Any],
    port: int,
    *,
    allow_messages: bool = False,
    chat: ChatAPI | None = None,
    host: str = "127.0.0.1",
    queue_size: int = 8,
    timeout: float = 30,
    inference_timeout: float = 30,
    load_timeout: float = 600,
    warmup_text: str | None = None,
) -> None:
    try:
        import uvicorn
    except ImportError as exc:
        raise ValueError("Install the serve extra to start the HTTP server") from exc

    app = create_app(
        load,
        allow_messages=allow_messages,
        chat=chat,
        queue_size=queue_size,
        timeout=timeout,
        inference_timeout=inference_timeout,
        load_timeout=load_timeout,
        warmup_text=warmup_text,
    )

    class InferenceServer(uvicorn.Server):
        received_sigint = False

        async def startup(self, sockets: Any = None) -> None:
            await super().startup(sockets=sockets)
            if self.started and not self.should_exit:
                progress.notice("HTTP server ready")

        def handle_exit(self, sig: int, frame: Any) -> None:
            if sig == signal.SIGINT:
                self.received_sigint = True
            super().handle_exit(sig, frame)
            # A second Ctrl+C must break our wait, but Uvicorn's force_exit
            # would also skip the lifespan shutdown that reaps the model.
            force = self.force_exit
            self.force_exit = False
            # Uvicorn checks should_exit only after lifespan startup returns.
            # Cancel the load task, never the lifespan that reaps its process.
            app.state.exit_requested = True
            startup = app.state.startup
            if startup is not None:
                startup.get_loop().call_soon_threadsafe(startup.cancel)
            else:
                asyncio.get_running_loop().call_soon_threadsafe(app.state.drain, force)

        async def shutdown(self, sockets: Any = None) -> None:
            app.state.drain()
            # Uvicorn's send grace starts only after the active request settles.
            # Supervision owns the model deadline, independently of HTTP expiry.
            # Only a second Ctrl+C may release this wait before supervision settles.
            if app.state.active is not None:
                _, completion = app.state.active
                await asyncio.wait([completion])
            await super().shutdown(sockets=sockets)

    with _server_logging() as writer:
        app.state.server_writer = writer
        server = InferenceServer(
            uvicorn.Config(
                app,
                host=host,
                port=port,
                http=_http_protocol(),
                access_log=False,
                log_config=None,
                timeout_graceful_shutdown=SEND_GRACE,
            )
        )
        app.state.request_exit = lambda: setattr(server, "should_exit", True)
        try:
            server.run()
        except KeyboardInterrupt:
            # Uvicorn replays SIGINT after cleanup. Keep the actual failure, if any.
            if not (server.received_sigint and server.started and app.state.shutdown_complete):
                raise
        if app.state.failure or not server.started:
            failure = app.state.failure or "HTTP server failed to start"
            writer.write(f"guardrail-tuner: {failure}")
            raise ServeError(failure, reported=True)
