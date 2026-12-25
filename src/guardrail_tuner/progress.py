"""Process-local CLI progress. Worker events are observations, not a liveness guarantee."""

from __future__ import annotations

import inspect
import math
import os
import queue
import signal
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_LABELS = {
    "startup": "Checking configuration",
    "environment": "Checking environment",
    "environment_wait": "Waiting for another environment setup",
    "environment_check": "Verifying environment",
    "environment_resolve": "Resolving dependencies",
    "environment_download": "Downloading packages",
    "environment_install": "Installing environment",
    "data": "Checking dataset",
    "download": "Downloading dataset",
    "worker_start": "Starting model worker",
    "load": "Loading model",
    "request": "Processing request",
    "validation": "Validating inputs and runtime",
    "preparation": "Preparing inference backend",
    "preflight": "Checking backend",
    "warmup": "Warming up",
    "inference": "Running inference",
    "complete": "Operation complete",
    "quality": "Evaluating quality",
    "archive": "Saving archive",
    "report": "Building report",
    "evaluation": "Starting evaluation",
    "shutdown": "Closing worker",
}
_active: _Progress | None = None


class StallTimeout(TimeoutError):
    def __init__(
        self, phase: str, elapsed: float, limit: float, event: dict[str, Any] | None = None
    ) -> None:
        self.phase = phase
        self.event = event or {"phase": phase}
        self.elapsed = elapsed
        self.limit = limit
        super().__init__(
            f"No progress during {phase} for {elapsed:.1f}s (limit {limit:g}s). "
            "Check the last stage or increase --stall-timeout for long operations."
        )


def seconds(value: str) -> float:
    n = float(value)
    if not math.isfinite(n) or n <= 0:
        raise ValueError("Expected positive finite seconds")
    return n


class _Progress:
    def __init__(self, limit: float | None, quiet: bool) -> None:
        self.limit = limit
        self.quiet = quiet
        self.requests = False
        self.lock = threading.RLock()
        self.start = self.last = time.monotonic()
        self.phase = ""
        self.event: dict[str, Any] | None = None
        self.count = -1
        self.reminder = 30
        self.warned = False
        self.lines: queue.Queue[str] = queue.Queue(64)
        self.stop = threading.Event()

    def emit(self, text: str, warning: bool = False, *, timestamp: bool = True) -> None:
        if self.quiet and not warning:
            return
        elapsed = int(time.monotonic() - self.start)
        try:
            self.lines.put_nowait(
                f"[{elapsed // 60:02}:{elapsed % 60:02}] {text}" if timestamp else text
            )
        except queue.Full:
            pass  # A slow consumer must not stall inference.

    def write(self) -> None:
        stream = sys.stderr
        if stream is None:
            return
        while not self.stop.is_set() or not self.lines.empty():
            try:
                line = self.lines.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                if stream is sys.__stderr__ and stream is not None:
                    # Avoid holding Python's buffered I/O lock at interpreter shutdown.
                    os.write(stream.fileno(), (line + "\n").encode("utf-8", "backslashreplace"))
                else:
                    print(line, file=stream, flush=True)
            except (OSError, ValueError):
                return

    def report(self) -> None:
        while not self.stop.wait(0.5):
            with self.lock:
                age = int(time.monotonic() - self.last)
                if not self.phase or age < self.reminder:
                    continue
                self.reminder = age + 30
                warning = age >= 120 and not self.warned
                self.warned |= warning
                prefix = "Warning: " if warning else ""
                self.emit(f"{prefix}{self.phase}: no new progress for {age}s", warning)

    def observe(
        self, phase: str, count: int | None, label: str, event: dict[str, Any] | None = None
    ) -> None:
        with self.lock:
            now = time.monotonic()
            if self.phase and phase and self.limit is not None and now - self.last >= self.limit:
                # An event arriving after expiry cannot rescue a stalled operation.
                return
            changed = self.phase != phase
            if not changed and (count is None or count <= self.count):
                return
            self.phase = phase
            self.event = event
            self.last = now
            self.count = count if count is not None else -1
            self.warned = False
            self.reminder = 30
            if label and changed and not self.requests:
                self.emit(label)


@contextmanager
def session(limit: float | None, quiet: bool) -> Iterator[None]:
    """One command per process; request and stderr readers run on other threads."""
    global _active
    previous = _active
    current = _Progress(limit, quiet)
    _active = current
    writer = threading.Thread(target=current.write, daemon=True)
    timer = threading.Thread(target=current.report, daemon=True)
    writer.start()
    timer.start()
    try:
        stage("startup")
        yield
    finally:
        _active = previous
        current.stop.set()
        writer.join(timeout=0.2)
        timer.join(timeout=0.2)


def stage(name: str, completed: int | None = None) -> None:
    current = _active
    if current and name in _LABELS:
        current.observe(name, completed, _LABELS[name])


def evaluation_event(record: dict[str, Any]) -> None:
    # Only called with the re-sanitized event from cli_events.Observation.
    current = _active
    if current is None:
        return
    keys = ("variant", "bucket", "batch_size", "series", "block", "side")
    detail = " ".join(f"{k}={record[k]}" for k in keys if k in record)
    phase = str(record["phase"])
    label = f"{phase} {detail}".rstrip()
    if phase != "unknown" and "operation" not in record:
        current.observe(label, record.get("completed"), "guardrail-tuner: " + label, record)


def hub_options(download: Any) -> dict[str, Any]:
    """Hub 0.x does not always expose a byte callback. Never log a remote name."""
    current = _active
    if current is None or "tqdm_class" not in inspect.signature(download).parameters:
        return {}
    from huggingface_hub.utils.tqdm import tqdm

    class Counter(tqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **{**kwargs, "disable": True})

        def update(self, n: int = 1) -> None:
            if n > 0 and current is not None and current is _active:
                with current.lock:
                    if current.phase == "download":
                        current.observe("download", current.count + n, "")

    return {"tqdm_class": Counter}


def notice(message: str) -> None:
    if _active:
        _active.emit(message)


def diagnostic(message: str) -> None:
    if _active:
        _active.emit(message, warning=True, timestamp=False)
    else:
        print(message, file=sys.stderr)


def idle() -> None:
    if _active:
        _active.observe("", None, "")


def quiet_requests() -> None:
    if _active:
        _active.requests = True


def remaining_stall() -> float | None:
    current = _active
    if current and current.limit is not None:
        with current.lock:
            if current.phase:
                return max(0.0, current.limit - (time.monotonic() - current.last))
    return None


def check_stall() -> None:
    current = _active
    if current and current.limit is not None:
        with current.lock:
            age = time.monotonic() - current.last
            if current.phase and age >= current.limit:
                raise StallTimeout(current.phase, age, current.limit, current.event)


@contextmanager
def interruptible() -> Iterator[None]:
    """Bound synchronous parent-side I/O on Linux, outside the server's own loop."""
    if (
        not _active
        or _active.limit is None
        or threading.current_thread() is not threading.main_thread()
        or not hasattr(signal, "setitimer")
        or signal.getitimer(signal.ITIMER_REAL) != (0, 0)
    ):
        yield
        return

    def alarm(*_: Any) -> None:
        check_stall()
        remaining = remaining_stall()
        if remaining is not None:
            signal.setitimer(signal.ITIMER_REAL, max(0.001, remaining))

    previous = signal.signal(signal.SIGALRM, alarm)
    try:
        alarm()
        yield
        check_stall()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
