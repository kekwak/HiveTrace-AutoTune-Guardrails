"""Single-flight persistent JSONL subprocess with bounded request time and cleanup."""

import json
import os
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from typing import IO, Any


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


class PersistentJSONLRunner:
    def __init__(
        self,
        command: list[str],
        timeout: float,
        *,
        env: dict[str, str] | None = None,
        diagnostic_sink: Callable[[dict[str, Any]], None] | None = None,
        response_limit: int | None = 4 * 1024 * 1024,
    ) -> None:
        self.timeout = timeout
        self.response_limit = response_limit
        self.deadline: float | None = None
        self.closed = False
        self.diagnostic_sink = diagnostic_sink
        self.stderr_thread: threading.Thread | None = None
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
            self.close()
            raise

    def _diagnostic(self, code: str) -> None:
        if self.diagnostic_sink is not None:
            try:
                self.diagnostic_sink(
                    {
                        "kind": "error",
                        "phase": "unknown",
                        "code": code,
                        "returncode": self.process.poll(),
                    }
                )
            except Exception:
                pass

    def _drain_stderr(self) -> None:
        assert self.process.stderr is not None
        assert self.diagnostic_sink is not None
        drain_diagnostics(self.process.stderr, self.diagnostic_sink)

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
        if self.process.poll() is not None:
            self._diagnostic("worker_exit")
            raise ValueError(f"Runner exited with status {self.process.returncode}")
        try:
            request = json.dumps(row, allow_nan=False) + "\n"
            remaining = self.timeout
            if self.deadline is not None:
                remaining = self.deadline - time.monotonic()
                if remaining <= 0:
                    raise WorkerDeadlineExceeded
            self.requests.put_nowait(request)
            status, line = self.responses.get(timeout=min(remaining, threading.TIMEOUT_MAX))
        except queue.Full as exc:
            raise ValueError("Runner already has a pending request") from exc
        except queue.Empty as exc:
            if self.deadline is not None:
                raise WorkerDeadlineExceeded from exc
            self._diagnostic("timeout")
            self.close()
            raise ValueError("Runner failed: TimeoutExpired") from exc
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
        return value

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.process.poll() is None:
            self._stop(force=False)
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self._stop(force=True)
                try:
                    self.process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self._diagnostic("worker_exit")
        if os.name == "posix":
            self._stop(force=True)
        try:
            self.requests.put_nowait(None)
        except queue.Full:
            pass
        if self.thread.ident is not None:
            self.thread.join(timeout=1)
        stderr_thread = getattr(self, "stderr_thread", None)
        if stderr_thread is not None and stderr_thread.ident is not None:
            stderr_thread.join(timeout=1)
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

    def _stop(self, *, force: bool) -> None:
        try:
            if os.name == "posix":
                os.killpg(self.process.pid, signal.SIGKILL if force else signal.SIGTERM)
            elif force:
                self.process.kill()
            else:
                self.process.terminate()
        except ProcessLookupError:
            pass

    def __enter__(self) -> "PersistentJSONLRunner":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
