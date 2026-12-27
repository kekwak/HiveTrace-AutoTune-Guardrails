"""Single-flight transport and independent supervision for HTTP inference."""

import asyncio
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from .jsonl_process import PersistentJSONLRunner, WorkerDeadlineExceeded


class WorkerControl:
    """Own the child before its load handshake, including when that handshake hangs."""

    def __init__(self) -> None:
        self.runner: PersistentJSONLRunner | None = None
        self.deadline = 0.0
        self._closed = False
        self._stop_by: float | None = None
        self.force_requested = threading.Event()
        self._jobs: queue.SimpleQueue[Callable[[], None] | None] = queue.SimpleQueue()
        # ThreadPoolExecutor joins even abandoned calls at interpreter shutdown.
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()
        # Reserve cleanup before spawning the model. A stuck call may exhaust
        # the process/thread quota and cannot service its own stop request.
        self._shutdown: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._stopped: Future[None] = Future()
        try:
            threading.Thread(target=self._terminate, daemon=True).start()
        except RuntimeError:
            self._jobs.put(None)
            raise

    def _work(self) -> None:
        while (job := self._jobs.get()) is not None:
            job()

    def attach(self, runner: PersistentJSONLRunner) -> None:
        self.runner = runner
        if self._closed:  # The deadline may have elapsed during process creation.
            runner.close(deadline=self._stop_by, force_requested=self.force_requested.is_set)
            raise WorkerDeadlineExceeded
        runner.deadline = self.deadline

    async def call(self, fn: Callable[[], Any], deadline: float) -> Any:
        result: Future[Any] = Future()
        self.deadline = deadline
        if self.runner is not None:
            self.runner.deadline = deadline

        def invoke() -> None:
            if not result.set_running_or_notify_cancel():
                return
            try:
                if self._closed or time.monotonic() >= deadline:
                    raise WorkerDeadlineExceeded
                result.set_result(fn())
            except BaseException as exc:
                result.set_exception(exc)

        self._jobs.put(invoke)
        completion = asyncio.wrap_future(result)
        try:
            done, _ = await asyncio.wait([completion], timeout=deadline - time.monotonic())
            if not done or time.monotonic() >= deadline:
                if done:
                    completion.exception()  # Consume late exceptions without overriding timeout.
                raise WorkerDeadlineExceeded
            return completion.result()
        finally:
            completion.cancel()

    def stop(self, runtime: Any, *, deadline: float | None = None) -> asyncio.Future[None]:
        if not self._closed:
            self._stop_by = deadline
            self._closed = True
            self._jobs.put(None)
            self._shutdown.put(runtime)
        return asyncio.wrap_future(self._stopped)

    def _terminate(self) -> None:
        runtime = self._shutdown.get()
        failure: BaseException | None = None
        try:
            if self.runner is not None:
                self.runner.close(
                    deadline=self._stop_by, force_requested=self.force_requested.is_set
                )
        except BaseException as error:
            failure = error
        try:
            close = getattr(runtime, "close", None)
            if callable(close):
                close()
        except BaseException as error:
            if failure is None:
                failure = error
        remaining = 1 if self._stop_by is None else max(0, self._stop_by - time.monotonic())
        self._thread.join(timeout=min(1, remaining))
        if failure is None and self._thread.is_alive():
            failure = WorkerDeadlineExceeded("Worker call did not stop")
        if failure is None and self._stop_by is not None and time.monotonic() >= self._stop_by:
            failure = WorkerDeadlineExceeded("Worker shutdown deadline exceeded")
        if failure is None:
            self._stopped.set_result(None)
        else:
            self._stopped.set_exception(failure)
