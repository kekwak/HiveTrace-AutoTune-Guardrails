"""Single-flight transport and independent supervision for HTTP inference."""

import asyncio
import queue
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from .jsonl_process import PersistentJSONLRunner, WorkerDeadlineExceeded


class WorkerControl:
    """Own the child before its load handshake, including when that handshake hangs."""

    def __init__(self) -> None:
        self.runner: PersistentJSONLRunner | None = None
        self.deadline = 0.0
        self._closed = False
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
            runner.close()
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

    def stop(self, runtime: Any) -> asyncio.Future[None]:
        if not self._closed:
            self._closed = True
            self._jobs.put(None)
            self._shutdown.put(runtime)
        return asyncio.wrap_future(self._stopped)

    def _terminate(self) -> None:
        runtime = self._shutdown.get()
        try:
            if self.runner is not None:
                self.runner.close()
            close = getattr(runtime, "close", None)
            if callable(close):
                close()
            self._thread.join(timeout=1)
        finally:
            self._stopped.set_result(None)


class LocalInference:
    """Serve a v1 model or an exported v2 classifier in the current Python environment."""

    def __init__(self, config: dict[str, Any], control: WorkerControl) -> None:
        # Local models previously returned their full outputs without the native 4 MiB cap.
        # Resolve the same installation as the parent, not a package in the caller's cwd.
        worker = Path(__file__).resolve().with_name("serve_worker.py")
        self.runner = PersistentJSONLRunner(
            [sys.executable, str(worker)],
            timeout=0,
            response_limit=None,
        )
        control.attach(self.runner)
        ready = self.runner.run({"operation": "load", "config": config})
        if ready.get("status") != "ready":
            raise ValueError("Model initialization failed")
        self.rules = ready.get("rules")

    def predict(self, inputs: list[Any]) -> list[Any]:
        result = self.runner.run({"operation": "predict", "inputs": inputs})
        outputs = result.get("outputs")
        if result.get("status") != "passed" or not isinstance(outputs, list):
            raise ValueError("Invalid inference response")
        self.rules = result.get("rules")
        return outputs

    def rule_report(self) -> Any:
        return self.rules
