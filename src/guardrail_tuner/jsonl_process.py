"""Single-flight persistent JSONL subprocess with bounded request time and cleanup."""

import json
import math
import os
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from typing import IO, Any

from . import progress

_CLEANUP_GRACE = 5.0
_ABORT_GRACE = 1.0


def drain_diagnostics(stream: IO[str], sink: Callable[[dict[str, Any]], None]) -> None:
    """Drain arbitrary stderr with bounded buffers; forward only protocol records."""
    continuation = False
    try:
        while True:
            line = stream.readline(16385)
            if not line:
                return
            complete = line.endswith("\n")
            if not continuation and complete and line.startswith("U1_DIAGNOSTIC "):
                try:
                    value = json.loads(line[len("U1_DIAGNOSTIC ") :])
                    if isinstance(value, dict):
                        sink(value)
                except Exception:
                    # Diagnostics never decide whether a model operation succeeded.
                    pass
            continuation = not complete
    except (OSError, ValueError, UnicodeError):
        return


class WorkerDeadlineExceeded(TimeoutError):
    """Serve must report the timeout before waiting for the child to exit."""


class WorkerRequestTimeout(ValueError):
    """An ordinary run expired before any errors produced by its cleanup."""

    def __init__(self, record: dict[str, Any]) -> None:
        self.record = record
        super().__init__("Runner failed: TimeoutExpired")


def check_worker_stall(deadline: float) -> None:
    """Keep the earlier limit authoritative even if both expired while descheduled."""
    try:
        progress.check_stall()
    except progress.StallTimeout as error:
        if time.monotonic() - (error.elapsed - error.limit) < deadline:
            raise


class OperationDiagnostics:
    """One operation's confirmed stages; never retain request data or event history."""

    PHASES = frozenset(
        (
            "load",
            "warmup",
            "http_read",
            "queue",
            "worker",
            "validation",
            "preparation",
            "preflight",
            "inference",
            "complete",
            "unknown",
        )
    )

    def __init__(self, operation: int = 0, *, track_worker: bool = False) -> None:
        self._lock = threading.Lock()
        self._track_worker = track_worker
        self.begin(operation)

    def begin(self, operation: int) -> None:
        with self._lock:
            self.operation = operation
            self.started = self.observed = time.monotonic()
            self.phase = "unknown"
            self.offset = 0.0
            self._last_event = -1.0
            self._completed = -1
            self._active = True
            self.durations: dict[str, float] = {}

    def finish(self) -> None:
        # stdout and stderr are drained independently. Keep the snapshot, but
        # never let a late event reactivate an idle server or the next operation.
        with self._lock:
            self._active = False

    def _stage(self, phase: str, elapsed: float) -> None:
        if self.phase != "unknown":
            self.durations[self.phase] = self.durations.get(self.phase, 0.0) + elapsed - self.offset
        self.phase = phase
        self.offset = elapsed
        self.observed = time.monotonic()

    def stage(self, phase: str) -> None:
        with self._lock:
            self._stage(
                phase if phase in self.PHASES else "unknown", time.monotonic() - self.started
            )

    def receive(self, record: dict[str, Any]) -> None:
        operation = record.get("operation")
        phase = record.get("phase")
        value = record.get("elapsed_seconds")
        if (
            record.get("kind") != "stage"
            or type(operation) is not int
            or not isinstance(phase, str)
            or phase not in self.PHASES
            or phase in ("http_read", "queue", "worker", "unknown")
            or not isinstance(value, (int, float))
            or isinstance(value, bool)
        ):
            return
        try:
            elapsed = float(value)
        except OverflowError:
            return
        if not math.isfinite(elapsed) or elapsed < 0:
            return
        count = record.get("completed")
        if count is not None and (type(count) is not int or count < 0):
            return
        with self._lock:
            if not self._active or operation != self.operation or elapsed <= self._last_event:
                return
            self._last_event = elapsed
            if self.phase == "complete" or (
                phase == self.phase and (count is None or count <= self._completed)
            ):
                return
            if self._track_worker and progress.remaining_stall() == 0:
                return
            self._completed = count if count is not None else -1
            self._stage(phase, elapsed)
            if self._track_worker:
                progress.stage(phase, count)

    def snapshot(self, operation: int | None = None) -> dict[str, Any]:
        with self._lock:
            if operation is not None and operation != self.operation:
                return {"operation": operation, "phase": "unknown"}
            now = time.monotonic()
            return {
                "operation": self.operation,
                "phase": self.phase,
                "elapsed_seconds": max(0.0, now - self.started),
                # This is time since observation, not proof of where unobserved time went.
                "since_stage_event_seconds": max(0.0, now - self.observed),
                "durations_seconds": dict(self.durations),
            }


class PersistentJSONLRunner:
    def __init__(
        self,
        command: list[str],
        timeout: float,
        *,
        env: dict[str, str] | None = None,
        diagnostic_sink: Callable[[dict[str, Any]], None] | None = None,
        diagnostic_operations: bool = False,
        on_exit: Callable[[], None] | None = None,
        response_limit: int | None = 4 * 1024 * 1024,
    ) -> None:
        self.timeout = timeout
        self.response_limit = response_limit
        self.deadline: float | None = None
        self.closed = False
        self._response_received = False
        self.diagnostic_sink = diagnostic_sink
        self.diagnostic_operations = diagnostic_operations
        self.on_exit = on_exit
        self.operation = 0
        self.diagnostics = OperationDiagnostics(track_worker=diagnostic_operations)
        self.diagnostics.finish()
        self.stderr_thread: threading.Thread | None = None
        self._diagnostic_ready = threading.Event()
        self.requests: queue.Queue[str | None] = queue.Queue(maxsize=1)
        self.responses: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE if diagnostic_sink is not None else subprocess.DEVNULL,
                text=True,
                errors="replace",
                bufsize=1,
                env=env,
                start_new_session=os.name == "posix",
            )
        except OSError as exc:
            raise ValueError(f"Runner failed: {type(exc).__name__}") from exc
        self.thread = threading.Thread(target=self._worker, daemon=True)
        try:
            self.thread.start()
            if diagnostic_sink is not None:
                self.stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
                self.stderr_thread.start()
        except RuntimeError:
            # The caller cannot supervise the process until construction returns.
            with suppress(Exception):
                self.close()
            raise

    def _diagnostic(self, code: str, *, phase: str = "unknown") -> dict[str, Any]:
        record = {
            "kind": "error",
            "phase": phase,
            "code": code,
            "returncode": self.process.poll(),
        }
        if self.diagnostic_sink is not None:
            try:
                self.diagnostic_sink(record)
            except Exception:
                pass
        return record

    def _drain_stderr(self) -> None:
        assert self.process.stderr is not None
        assert self.diagnostic_sink is not None

        def receive(record: dict[str, Any]) -> None:
            self.diagnostics.receive(record)
            assert self.diagnostic_sink is not None
            self.diagnostic_sink(record)
            if record.get("kind") == "error":
                self._diagnostic_ready.set()

        try:
            drain_diagnostics(self.process.stderr, receive)
        finally:
            self._diagnostic_ready.set()

    def wait_for_startup_diagnostic(self, deadline: float) -> None:
        # A worker may keep stderr open while cleaning up after the error.
        if self.stderr_thread is not None:
            self._diagnostic_ready.wait(timeout=min(1.0, max(0.0, deadline - time.monotonic())))

    def _worker(self) -> None:
        assert self.process.stdin is not None and self.process.stdout is not None
        while True:
            request = self.requests.get()
            if request is None:
                return
            try:
                self.process.stdin.write(request)
                self.process.stdin.flush()
                limit = self.response_limit
                line = self.process.stdout.readline(-1 if limit is None else limit + 1)
                if not line:
                    self.responses.put(("error", "Runner closed stdout before responding"))
                    return
                if (limit is not None and len(line) > limit) or not line.endswith("\n"):
                    self.responses.put(
                        ("error", "Runner response exceeds line limit or lacks newline")
                    )
                    return
                self.responses.put(("ok", line))
            except (OSError, ValueError):
                self.responses.put(("error", "Runner pipe failed"))
                return

    def run(self, row: dict[str, Any]) -> dict[str, Any]:
        self._response_received = False
        if self.closed:
            raise ValueError("Runner is closed")
        if self.process.poll() is not None:
            self._diagnostic("worker_exit")
            raise ValueError(f"Runner exited with status {self.process.returncode}")
        deadline = self.deadline if self.deadline is not None else time.monotonic() + self.timeout
        try:
            check_worker_stall(deadline)
            if self.deadline is None and row.get("operation") == "predict":
                progress.stage("request")
            self.operation += 1
            self.diagnostics.begin(self.operation)
            if self.diagnostic_operations:
                row = {**row, "diagnostic_operation": self.operation}
            request = json.dumps(row, allow_nan=False) + "\n"
            check_worker_stall(deadline)
            if time.monotonic() >= deadline:
                raise queue.Empty
            self.requests.put_nowait(request)
            while True:
                check_worker_stall(deadline)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise queue.Empty
                stall = progress.remaining_stall()
                if stall is not None:
                    remaining = min(remaining, stall)
                try:
                    status, line = self.responses.get(timeout=min(remaining, threading.TIMEOUT_MAX))
                except queue.Empty:
                    # The stderr thread may have confirmed progress during this wait.
                    continue
                check_worker_stall(deadline)
                if time.monotonic() >= deadline:
                    raise queue.Empty
                break
        except progress.StallTimeout:
            if self.deadline is None:
                with suppress(Exception):
                    self.close()
            raise
        except queue.Full as exc:
            raise ValueError("Runner already has a pending request") from exc
        except queue.Empty as exc:
            if self.deadline is not None:
                raise WorkerDeadlineExceeded from exc
            error = WorkerRequestTimeout(
                self._diagnostic("timeout", phase=self.diagnostics.snapshot()["phase"])
            )
            with suppress(Exception):
                self.close()
            raise error from exc
        finally:
            self.diagnostics.finish()
        if status != "ok":
            self._diagnostic("worker_response")
            raise ValueError(str(line))
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            self._diagnostic("worker_response")
            raise ValueError("Runner returned invalid JSON") from exc
        if not isinstance(value, dict):
            self._diagnostic("worker_response")
            raise ValueError("Runner response must be a JSON object")
        self._response_received = True
        return value

    def _wait_for_exit(
        self, grace: float, deadline: float | None, force_requested: Callable[[], bool] | None
    ) -> None:
        stop_by = time.monotonic() + grace
        if deadline is not None:
            stop_by = min(stop_by, deadline)
        while True:
            remaining = max(0.0, stop_by - time.monotonic())
            if force_requested is not None:
                # A second Ctrl+C during serve must interrupt the grace period.
                remaining = 0.0 if force_requested() else min(remaining, 0.1)
            try:
                self.process.wait(timeout=remaining)
                return
            except subprocess.TimeoutExpired:
                if force_requested is None or not remaining or time.monotonic() >= stop_by:
                    raise

    def close(
        self,
        *,
        deadline: float | None = None,
        force_requested: Callable[[], bool] | None = None,
    ) -> None:
        if self.closed:
            return
        self.closed = True

        def remaining() -> float:
            return 1 if deadline is None else min(1, max(0, deadline - time.monotonic()))

        terminating = self.process.poll() is None
        term_sent = False
        force_authorized = False
        interrupted = None
        if terminating:
            try:
                if self._response_received:
                    # The writer flushed before reading the reply. EOF lets the
                    # native worker finish adapter.close() without interrupting it.
                    assert self.process.stdin is not None
                    with suppress(OSError):
                        self.process.stdin.close()
                    grace = _CLEANUP_GRACE
                else:
                    # The writer may be blocked; never close its pipe here.
                    term_sent = self._stop(force=False)
                    grace = _ABORT_GRACE
                self._wait_for_exit(grace, deadline, force_requested)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                if isinstance(error, KeyboardInterrupt):
                    interrupted = error
                # A second interrupt after the kill cannot authorize it retroactively.
                force_authorized = force_requested is not None and force_requested()
                self._stop(force=True)
                try:
                    self.process.wait(timeout=remaining())
                except subprocess.TimeoutExpired:
                    self._diagnostic("worker_exit")
        if os.name == "posix":
            self._stop(force=True)
        on_exit = getattr(self, "on_exit", None)
        if on_exit is not None and self.process.poll() is not None:
            on_exit()
        try:
            self.requests.put_nowait(None)
        except queue.Full:
            pass
        if self.thread.ident is not None:
            self.thread.join(timeout=remaining())
        stderr_thread = getattr(self, "stderr_thread", None)
        if stderr_thread is not None and stderr_thread.ident is not None:
            stderr_thread.join(timeout=remaining())
        if stderr_thread is None or not stderr_thread.is_alive():
            if self.process.stderr is not None:
                self.process.stderr.close()
        if not self.thread.is_alive():
            for pipe in (self.process.stdin, self.process.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        # Closing stdin can flush buffered bytes into an exited child.
                        pass
        code = self.process.poll()
        if interrupted is not None:
            raise interrupted
        if code is None:
            raise WorkerDeadlineExceeded("Worker process termination was not confirmed")
        if code != 0:
            # A shutdown deadline bounds cleanup; only explicit force intent
            # permits treating SIGKILL as a successful shutdown.
            if (
                terminating
                and os.name == "posix"
                and (
                    (term_sent and code == -signal.SIGTERM)
                    or (force_authorized and code == -signal.SIGKILL)
                )
            ):
                return
            raise RuntimeError(f"Worker exited with status {code} during shutdown")

    def _stop(self, *, force: bool) -> bool:
        try:
            if os.name == "posix":
                os.killpg(self.process.pid, signal.SIGKILL if force else signal.SIGTERM)
            elif force:
                self.process.kill()
            else:
                self.process.terminate()
        except ProcessLookupError:
            return False
        return True

    def __enter__(self) -> "PersistentJSONLRunner":
        return self

    def __exit__(self, exc_type: Any, *args: Any) -> None:
        if exc_type is None:
            self.close()
        else:
            with suppress(Exception):
                self.close()
