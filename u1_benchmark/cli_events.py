"""Optional CLI observation. No request content or exception messages cross this channel."""

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

from .precision import PrecisionError

EVENT_FILE = "U1_CLI_EVENTS_FILE"
PHASES = {
    "environment",
    "reference",
    "baseline",
    "candidate",
    "setup",
    "validation",
    "load",
    "preflight",
    "preparation",
    "warmup",
    "latency",
    "quality",
    "profile",
    "report",
    "archive",
    "inference",
    "startup",
    "shutdown",
    "complete",
    "unknown",
}
# Local CLI phases are valid in stall reports, not in the worker event stream.
STALL_PHASES = PHASES | {
    "environment_wait",
    "environment_check",
    "environment_resolve",
    "environment_download",
    "environment_install",
    "data",
    "download",
    "worker_start",
    "request",
    "evaluation",
}
ACTIONS = {
    "unsupported_input": "Check the message roles and input token limit for this model.",
    "onnx_invalid": "Check the ONNX graph, external data and hashes; rebuild with gt plan --onnx.",
    "invalid_configuration": "Verify the configuration and input contract.",
    "invalid_archive": "Check the original archive and restore missing or damaged files.",
    "environment_missing": "Use --setup-env with a supported lock or supply an environment.",
    "reference_incompatible": "Use a complete baseline with matching data and execution settings.",
    "checkpoint_access": "Check Hugging Face authorization and checkpoint access in the worker.",
    "unsupported_backend": "Check the backend and pinned dependencies; no fallback was used.",
    "out_of_memory": "Workload exceeds available memory; review the batch configuration.",
    "timeout": "Inspect the partial results and the configured time limit.",
    "stall_timeout": "Check the last stage and --stall-timeout.",
    "interrupted": "The run was interrupted; inspect its partial results before restarting.",
    "worker_response": "The worker did not return a valid response; inspect the diagnostic file.",
    "worker_exit": "Worker exited before completion; inspect diagnostics and partial results.",
    "runtime_failure": "Inspect the diagnostic file and pinned environment; no fallback was used.",
}
TYPE_CODES = {
    "InputRejected": "unsupported_input",
    "UsageError": "invalid_configuration",
    "ONNXArtifactError": "onnx_invalid",
    "PinnedEnvironmentMissing": "environment_missing",
    "ReferenceMismatch": "reference_incompatible",
    "OutOfMemoryError": "out_of_memory",
    "GatedRepoError": "checkpoint_access",
    "RepositoryNotFoundError": "checkpoint_access",
    "UnsupportedBackend": "unsupported_backend",
    "NotImplementedError": "unsupported_backend",
    "TimeoutError": "timeout",
    "StallTimeout": "stall_timeout",
    "TimeoutExpired": "timeout",
    "KeyboardInterrupt": "interrupted",
    "JSONDecodeError": "invalid_configuration",
    "ValueError": "invalid_configuration",
    "KeyError": "invalid_configuration",
    "TypeError": "invalid_configuration",
    "ConfigurationError": "invalid_configuration",
    "DataError": "invalid_configuration",
    "InvalidArtifact": "reference_incompatible",
}
TYPES = set(TYPE_CODES) | {
    "OSError",
    "FileNotFoundError",
    "PermissionError",
    "RuntimeError",
    "PrecisionError",
    "ImportError",
    "ModuleNotFoundError",
    "AssertionError",
    "UnknownError",
}
_job = {}
_phase = "startup"
_write_failed = False


def job_context(job):
    global _job
    _job = {k: job[k] for k in ("variant", "bucket", "batch_size", "block", "side") if k in job}
    if "quality_batch_size" in job:
        _job["batch_size"] = job["quality_batch_size"]
    if job.get("phase") in ("aa", "ab", "baseline", "search"):
        _job["series"] = job["phase"]


def sanitize(record):
    """Revalidate subprocess records; unknown fields are never forwarded."""
    if not isinstance(record, dict):
        return None
    kind = record.get("kind")
    if kind == "warning":
        return {"kind": kind, "code": "observation_unavailable"}
    if kind not in ("stage", "error"):
        return None
    stall = kind == "error" and record.get("code") == "stall_timeout"
    phases = STALL_PHASES if stall else PHASES
    result = {
        "kind": kind,
        "phase": record.get("phase")
        if isinstance(record.get("phase"), str) and record["phase"] in phases
        else "unknown",
    }
    if stall:
        for field in ("elapsed_seconds", "stall_timeout_seconds"):
            value = record.get(field)
            if type(value) in (int, float) and 0 <= value < float("inf"):
                result[field] = value
    if kind == "stage":
        completed = record.get("completed")
        if type(completed) is int and 0 < completed < 2**63:
            result["completed"] = completed
        operation = record.get("operation")
        elapsed = record.get("elapsed_seconds")
        if type(operation) is int and 0 < operation < 2**63:
            result["operation"] = operation
            if type(elapsed) in (int, float) and 0 <= elapsed < float("inf"):
                result["elapsed_seconds"] = elapsed
    for field in ("variant", "side"):
        if record.get(field) in ("baseline", "candidate", "a", "b"):
            result[field] = record[field]
    if record.get("series") in ("aa", "ab", "baseline", "search"):
        result["series"] = record["series"]
    bucket = record.get("bucket")
    if (
        isinstance(bucket, str)
        and bucket.startswith("B")
        and bucket[1:].isdigit()
        and len(bucket) <= 4
    ):
        result["bucket"] = bucket
    for field in ("batch_size", "block"):
        if type(record.get(field)) is int and 0 <= record[field] < 1000000:
            result[field] = record[field]
    if kind == "error":
        code = record.get("code")
        result.update(
            code=code if isinstance(code, str) and code in ACTIONS else "runtime_failure",
            error_type=record.get("error_type")
            if isinstance(record.get("error_type"), str) and record["error_type"] in TYPES
            else "UnknownError",
        )
        result["action"] = ACTIONS[result["code"]]
        if record.get("precision_error_type") == "PrecisionError":
            result["precision_error_type"] = "PrecisionError"
        if type(record.get("returncode")) is int:
            result["returncode"] = record["returncode"]
        # Frame names and paths are reduced to trusted repository locations.
        result["frames"] = []
        frames = record.get("frames")
        for frame in frames[:32] if isinstance(frames, list) else []:
            if not isinstance(frame, dict):
                continue
            name = frame.get("file")
            if isinstance(name, str) and name in _source_names() and type(frame.get("line")) is int:
                result["frames"].append({"file": name, "line": frame["line"]})
    return result


def _source_names():
    root = Path(__file__).resolve().parents[1]
    return {
        str(p.relative_to(root))
        for folder in ("src/guardrail_tuner", "u1_benchmark", "tools")
        for p in (root / folder).glob("*.py")
    }


def error_record(error=None, *, phase=None, code=None, returncode=None):
    if isinstance(error, NativeFailure):
        return error.record
    # The guard remains fatal, but must not hide the operation that failed.
    drift = isinstance(error, PrecisionError) and error.operation_error is not None
    if drift:
        error = error.operation_error
    kind = type(error).__name__ if error is not None else "UnknownError"
    # Generic ValueError during runtime is not proof of a configuration error.
    inferred = TYPE_CODES.get(kind, "runtime_failure")
    if inferred == "unsupported_input":
        phase = "validation"
    if inferred == "invalid_configuration" and (phase or _phase) not in (
        "startup",
        "environment",
        "reference",
    ):
        inferred = "runtime_failure"
    frames = []
    tb = error.__traceback__ if error is not None else None
    root = Path(__file__).resolve().parents[1]
    while tb is not None:
        try:
            name = str(Path(tb.tb_frame.f_code.co_filename).resolve().relative_to(root))
            frames.append({"file": name, "line": tb.tb_lineno})
        except ValueError:
            pass
        tb = tb.tb_next
    return sanitize(
        {
            "kind": "error",
            "phase": phase or _phase,
            "code": code or inferred,
            "error_type": kind,
            "precision_error_type": "PrecisionError" if drift else None,
            "frames": frames,
            "returncode": returncode,
            **_job,
        }
    )


class NativeFailure(ValueError):
    def __init__(self, record):
        self.record = sanitize(record)
        if not self.record or self.record["kind"] != "error":
            self.record = error_record(code="worker_response")
        super().__init__(self.record["code"])


def _append(record):
    global _write_failed
    path = os.environ.get(EVENT_FILE)
    if not path:
        return
    try:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, (json.dumps(record, allow_nan=False) + "\n").encode())
        finally:
            os.close(fd)
    except OSError:
        if not _write_failed:
            _write_failed = True
            print("U1_DIAGNOSTIC " + json.dumps({"kind": "warning"}), file=sys.stderr)


def stage(phase, **context):
    global _phase
    _phase = phase if phase in PHASES else "unknown"
    if os.environ.get("U1_CLI_PROGRESS") == "1":
        _append(sanitize({"kind": "stage", "phase": _phase, **_job, **context}))


def operation_stage(operation, phase, started):
    """Inference supervision is independent of optional eval progress files."""
    global _phase
    _phase = phase if phase in PHASES else "unknown"
    record = sanitize(
        {
            "kind": "stage",
            "phase": _phase,
            "operation": operation,
            "elapsed_seconds": time.monotonic() - started,
        }
    )
    try:
        print("U1_DIAGNOSTIC " + json.dumps(record, allow_nan=False), file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def failure(error, *, phase=None, stderr=False):
    record = error_record(error, phase=phase)
    _append(record)
    if stderr and not os.environ.get(EVENT_FILE):
        print("U1_DIAGNOSTIC " + json.dumps(record), file=sys.stderr)
    return record


def _warn(message, on_warning):
    try:
        if on_warning is None:
            print(message, file=sys.stderr)
        else:
            on_warning(message)
    except (OSError, ValueError):
        pass


def persist(record, on_warning=None):
    """Failure to save diagnostics must not replace the original failure."""
    try:
        base = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
        parent = base / "guardrail-tuner/diagnostics"
        parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        directory = Path(tempfile.mkdtemp(prefix="invocation-", dir=parent))
        path = directory / "error.json"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            json.dump(sanitize(record), stream, indent=2, allow_nan=False)
            stream.write("\n")
        return str(path)
    except (OSError, ValueError):
        _warn(
            "guardrail-tuner: diagnostic file unavailable; original error retained.",
            on_warning,
        )
        return None


class Observation:
    """Observe only the current evaluation's private event file, outside model calls."""

    def __init__(self, *, quiet=False, on_stage=None, on_warning=None, stall_timeout=None):
        self.quiet = quiet
        self.on_stage = on_stage
        self.on_warning = on_warning
        self.poll_seconds = 0.1 if on_stage else 1.0
        if on_stage and stall_timeout is not None:
            self.poll_seconds = min(self.poll_seconds, max(0.001, stall_timeout / 4))
        self.errors = []
        self.warning = False
        self.offset = 0
        self.last = None
        self.stop = threading.Event()
        self.thread = None
        self.temp = None

    def warn(self):
        if not self.warning:
            self.warning = True
            _warn(
                "guardrail-tuner: progress/diagnostic observation unavailable; "
                "measurement continues.",
                self.on_warning,
            )

    def receive(self, value):
        record = sanitize(value)
        if record is None:
            self.warn()
        elif record["kind"] == "error":
            if record not in self.errors:
                self.errors.append(record)
        elif record["kind"] == "warning":
            self.warn()
        elif record != self.last:
            self.last = record
            if self.on_stage:
                self.on_stage(record)
                return
            if self.quiet or "completed" in record:
                return
            details = " ".join(
                f"{k}={record[k]}"
                for k in ("variant", "bucket", "batch_size", "series", "block", "side")
                if k in record
            )
            try:
                print(
                    f"guardrail-tuner: {record['phase']} {details}".rstrip(),
                    file=sys.stderr,
                    flush=True,
                )
            except OSError:
                self.warn()

    def drain(self, *, final=False):
        if self.temp is None:
            return
        try:
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                while True:
                    line = stream.readline(16385)
                    if not line:
                        break
                    if not line.endswith(b"\n"):
                        if final:
                            self.warn()
                        if len(line) > 16384:
                            self.warn()
                            self.offset = stream.tell()
                        break
                    self.offset = stream.tell()
                    if len(line) > 16384:
                        self.warn()
                        continue
                    try:
                        self.receive(json.loads(line))
                    except (ValueError, UnicodeError):
                        self.warn()
        except OSError:
            self.warn()

    def watch(self):
        while not self.stop.wait(self.poll_seconds):
            self.drain()

    def __enter__(self):
        job_context({})
        self.previous = {key: os.environ.get(key) for key in (EVENT_FILE, "U1_CLI_PROGRESS")}
        try:
            self.temp = tempfile.TemporaryDirectory(prefix="u1-cli-observation-")
            self.path = Path(self.temp.name) / "events.jsonl"
            self.path.touch(mode=0o600)
            os.environ[EVENT_FILE] = str(self.path)
            enabled = not self.quiet or self.on_stage is not None
            os.environ["U1_CLI_PROGRESS"] = "1" if enabled else "0"
            if enabled:
                self.thread = threading.Thread(target=self.watch, daemon=True)
                self.thread.start()
        except OSError:
            self.warn()
        return self

    def __exit__(self, *_):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        self.drain(final=True)
        for key, value in self.previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if self.temp is not None:
            try:
                self.temp.cleanup()
            except OSError:
                self.warn()

    def diagnostics(self):
        return [
            {**record, "diagnostic_path": persist(record, self.on_warning)}
            for record in self.errors
        ]
