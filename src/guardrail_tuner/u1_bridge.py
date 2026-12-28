"""Native orchestration; model runtimes stay in their pinned environments."""

import hashlib
import json
import os
import re
import signal
import subprocess
import tempfile
import threading
import time
import zipfile
from copy import deepcopy
from pathlib import Path
from typing import Any

from . import progress
from .chat_api import ChatAPI, InputRejected
from .jsonl_process import PersistentJSONLRunner, WorkerDeadlineExceeded, drain_diagnostics
from .resources import UsageError, module
from .resources import root as runtime_root
from .serve_process import WorkerControl
from .serving import serve_http


class PinnedEnvironmentMissing(ValueError):
    pass


class BaselineUnavailable(ValueError):
    """A standalone execution has no separate baseline to select."""


def sdk_metadata(spec: dict[str, Any]) -> dict[str, Any]:
    """Read the declared SDK config, never instantiate its model or preparer."""
    from .rules import rule_features

    adapter = spec["adapter"]
    if adapter in ("gliclass", "nandi_generation"):
        source = spec["weights"]
    elif adapter == "dual_head":
        source = spec["sdk_assets"]["backbone"]
    elif adapter == "gliner2_schema":
        source = spec.get("sdk_assets", {}).get("config", spec["weights"])
    else:
        source = spec["sdk_assets"]["config"]
    filename = source.get(
        "file", "rl_agent_config.json" if spec["adapter"] == "laya" else "config.json"
    )
    path = module("v4_preparation").source_path(source, [filename])
    path = path / filename if path.is_dir() else path
    config = read_document(str(path))
    if spec["adapter"] in ("gliner", "gliner2_schema"):
        source = spec["weights"]
        filename = "encoder_config/config.json"
        path = module("v4_preparation").source_path(source, [filename]) / filename
        config = read_document(str(path))
    elif adapter == "gliclass":
        config = config.get("encoder_config", config)
    return {
        "rule_features": rule_features(config),
        "source": {k: source[k] for k in ("repo", "revision", "file") if k in source},
    }


def require_full_run(config: dict[str, Any]) -> None:
    if config.get("pilot", False) is not False:
        raise UsageError(
            "gt eval requires pilot=false. For a short check use tools/benchmark.py run --pilot."
        )


def make_plan(raw: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    require_full_run(raw)
    if raw.get("candidate") is not None or raw.get("mode", "baseline") != "baseline":
        raise ValueError("plan --config requires a baseline-only U1 configuration")
    config = module("v4_config").validate_config(raw, require_data=False)
    family = config["baseline"]["adapter"]
    proposal = module("rule_capabilities").propose(
        config["baseline"],
        metadata["rule_features"],
        config["comparison"],
        config["batch_sizes_by_bucket"],
        config["buckets"],
    )
    if proposal is None:
        proposal = {
            "rules": [],
            "skipped": {},
            "warnings": ["No rule capability for this adapter."],
        }
    if not proposal["rules"]:
        return {
            "plan_version": 2,
            "status": "no_applicable_rules",
            "config": config,
            "rules": proposal,
            "quality_evaluated": False,
        }
    candidate = deepcopy(config["baseline"])
    candidate["execution"]["rules"] = proposal["rules"]
    if family == "halo" and "c7" in proposal["rules"]:
        candidate["execution"]["linear_attention"] = "fla"
    checked = module("v4_config").validate_config(
        {**config, "mode": "smoke", "candidate": candidate}, require_data=False
    )
    checked["mode"] = "search"
    return {
        "plan_version": 2,
        "status": "unverified",
        "config": checked,
        "rules": proposal,
        "comparison_design": "unpaired_reference",
        "quality_evaluated": False,
    }


def _onnx_sizes(config: dict[str, Any]) -> list[int]:
    sizes = {1}.union(*config["batch_sizes_by_bucket"].values())
    if config.get("quality_data"):
        sizes.update(config["quality_batch_sizes"])
    return sorted(sizes)


def make_onnx_plan(raw: dict[str, Any], path: str) -> dict[str, Any]:
    """The adapter still owns preparation, scoring and the ORT tensor contract."""
    require_full_run(raw)
    if raw.get("candidate") is not None or raw.get("mode", "baseline") != "baseline":
        raise UsageError("--onnx requires a baseline-only configuration.")
    validate = module("v4_config").validate_config
    config = validate(raw, require_data=False)
    candidate = deepcopy(config["baseline"])
    execution = candidate["execution"]
    if (
        config["comparison"] != "engineering"
        or execution["runtime"] != "eager"
        or execution["dtype"] != "float32"
        or execution.get("rules")
    ):
        raise UsageError("--onnx requires an FP32 eager engineering baseline without rules.")
    execution["runtime"] = "ort"
    try:
        checked = validate({**config, "mode": "smoke", "candidate": candidate}, require_data=False)
    except ValueError as error:
        raise UsageError("The configured adapter or input limit does not support ORT.") from error
    candidate = checked["candidate"]
    graph = module("onnx_artifact")
    try:
        manifest = graph.describe(path, candidate, _onnx_sizes(checked))
        graph.check_separation(manifest, candidate)
    except graph.ONNXArtifactError as error:
        raise UsageError(str(error)) from error
    candidate["execution"]["onnx_artifact"] = manifest
    checked["mode"] = "search"
    return {
        "plan_version": 2,
        "status": "provenance_unverified",
        "config": checked,
        "comparison_design": "unpaired_reference",
        "quality_evaluated": False,
    }


def validate_plan(
    document: dict[str, Any], *, execution_variant: str | None = None
) -> dict[str, Any]:
    if "execution" in document:
        raise ValueError("A native plan cannot contain a top-level execution")
    if document.get("plan_version") != 2 or not isinstance(document.get("config"), dict):
        raise ValueError("eval requires a version 2 plan from plan --config")
    if document.get("status") == "needs_inference_contract":
        raise UsageError("Complete the native inference contract before eval")
    config = deepcopy(document["config"])
    if execution_variant is None:
        require_full_run(config)
    config.pop("baseline_ref", None)
    config.update(mode="smoke", pilot=False)
    candidate = config.get("candidate")
    baseline_only = document.get("status") == "no_applicable_rules"
    proposal = document.get("rules", {})
    if not isinstance(proposal, dict):
        raise ValueError("Invalid rule declaration")
    saved_rules = []
    if candidate is not None:
        if not isinstance(candidate, dict) or not isinstance(candidate.get("execution"), dict):
            raise ValueError("Invalid candidate execution")
        if execution_variant != "baseline" or "onnx_artifact" not in candidate["execution"]:
            module("v4_config").variant(candidate)
        saved_rules = candidate["execution"].get("rules", [])
        if not isinstance(saved_rules, list) or not all(isinstance(r, str) for r in saved_rules):
            raise ValueError("Invalid candidate rules")
    elif not baseline_only:
        raise ValueError("Plan must contain a complete candidate")
    if proposal.get("rules", []) != saved_rules:
        raise ValueError("Saved rules differ from candidate execution")
    external_graph = candidate is not None and "onnx_artifact" in candidate["execution"]
    if external_graph != (document.get("status") == "provenance_unverified"):
        raise UsageError("The ONNX declaration changed. Rebuild with gt plan --config and --onnx.")
    if external_graph and proposal:
        raise UsageError("External ONNX plans cannot declare AutoTune rules.")
    if baseline_only:
        # Early v2 plans encoded an empty proposal as a duplicate of baseline.
        if saved_rules or proposal.get("rules") != []:
            raise ValueError("Baseline-only plan cannot declare optimizations")
        if candidate is not None:
            candidate["execution"].pop("rules", None)
            if candidate != config["baseline"]:
                raise ValueError("Baseline-only plan contains a distinct candidate")
        if execution_variant == "candidate":
            raise BaselineUnavailable("No candidate. Use --variant baseline.")
        config["mode"] = "baseline"
    if baseline_only or execution_variant == "baseline":
        config.pop("candidate", None)
    checked = module("v4_config").validate_config(config, require_data=False)
    declared = proposal.get("applicability")
    if declared is not None:
        caps = module("rule_capabilities")
        spec = candidate if candidate is not None else checked["baseline"]
        cap = caps.capability(spec["adapter"])
        if (
            not isinstance(declared, dict)
            or not isinstance(declared.get("cells"), dict)
            or cap is None
            or declared.get("adapter") != spec["adapter"]
            or declared.get("target") != cap.target
        ):
            raise ValueError("Saved rule capability differs from adapter")
        expected_cells = {
            f"{bucket}x{size}"
            for bucket, sizes in checked["batch_sizes_by_bucket"].items()
            for size in sizes
        }
        if set(declared.get("cells", {})) != expected_cells:
            raise ValueError("Saved rule scope has an incomplete grid")
        for key, cell in declared.get("cells", {}).items():
            bucket, size = key.rsplit("x", 1)
            if (
                not isinstance(cell, dict)
                or bucket not in checked["buckets"]
                or int(size) not in checked["batch_sizes_by_bucket"][bucket]
            ):
                raise ValueError("Saved rule scope differs from configured grid")
            active, _ = caps.scope(
                spec["adapter"],
                saved_rules,
                int(size),
                checked["buckets"][bucket]["max"],
            )
            if active != cell["eligible"]:
                raise ValueError("Saved rule scope differs from requested rules")
    return checked


def read_document(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser()
    document = _parse_document(source.read_text(encoding="utf-8"))
    if (
        document.get("plan_version") == 2
        and document.pop("environment_lock_relative_to", None) == "plan"
    ):
        config = document.get("config")
        lock = config.get("environment_lock") if isinstance(config, dict) else None
        if not isinstance(lock, dict) or lock.get("path") != "./environment.lock.json":
            raise ValueError("Invalid portable environment lock path")
        lock["path"] = str(source.absolute().parent / "environment.lock.json")
    return document


def _parse_document(text: str) -> dict[str, Any]:
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


class PresetUnavailable(ValueError):
    """No unambiguous, pinned native contract for a positional model ID."""


def _preset_documents(root: Path) -> dict[Path, dict[str, Any]]:
    """Read only files listed and pinned by this release, without consulting Git."""
    pins = read_document(Path(__file__).with_name("presets.json"))
    folder = root / "configs/v4"
    documents = {}
    for name, checksum in pins.items():
        path = folder / name
        if path.parent != folder or not path.is_file() or path.is_symlink():
            raise PresetUnavailable("Missing or invalid preset file")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise PresetUnavailable("Preset checksum mismatch")
        documents[path] = _parse_document(raw.decode("utf-8"))
    return documents


def resolve_preset(root: Path, model: str, revision: str | None) -> tuple[Path, dict[str, Any]]:
    if Path(model).is_dir():
        raise PresetUnavailable("Local models require an explicit contract")
    matches = []
    for path, raw in _preset_documents(root).items():
        if (
            raw.get("schema_version") == 4
            and raw.get("mode") == "baseline"
            and raw.get("candidate") is None
            and raw.get("baseline", {}).get("weights", {}).get("repo") == model
        ):
            matches.append((path, raw))
    if len(matches) != 1:
        raise PresetUnavailable("Ambiguous baseline presets" if matches else "No matching preset")
    path, raw = matches[0]
    pin = raw["baseline"]["weights"].get("revision")
    if not isinstance(pin, str) or not re.fullmatch("[0-9a-f]{40}", pin):
        raise PresetUnavailable("Preset weights must be pinned to a full commit")
    if revision is not None:
        if not revision.strip():
            raise PresetUnavailable("Specify a nonempty weights revision")
        resolved = revision
        if not re.fullmatch("[0-9a-fA-F]{40}", revision):
            from huggingface_hub import HfApi
            from huggingface_hub.errors import RevisionNotFoundError

            try:
                resolved = HfApi().model_info(repo_id=model, revision=revision).sha or ""
            except RevisionNotFoundError as exc:
                raise PresetUnavailable("Unknown weights revision") from exc
            except Exception as exc:
                events = module("cli_events")
                raise events.NativeFailure(
                    events.error_record(exc, code="checkpoint_access", phase="startup")
                ) from exc
        if resolved.lower() != pin:
            raise PresetUnavailable(f"Requested revision does not match pinned weights {pin}")
    return path, raw


def write_document(path: str | Path, document: dict[str, Any]) -> None:
    with Path(path).expanduser().open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def execution(document: dict[str, Any], variant: str, base: Path | None = None) -> dict[str, Any]:
    if "execution" in document and "plan_version" not in document:
        selects_baseline = False
        saved = document["execution"]
        if not isinstance(saved, dict) or saved.get("version") != 2:
            raise ValueError("Expected execution.version=2; rebuild with gt plan --config")
        result = deepcopy(saved)
        module("v4_config").normalize_environment(result)
    else:
        config = validate_plan(document, execution_variant=variant)
        selects_baseline = variant == "baseline"
        result = {
            "version": 2,
            "variant": config[variant],
            "environment": config["environment"],
            **(
                {"environment_lock": config["environment_lock"]}
                if "environment_lock" in config
                else {}
            ),
            "batch_size": 1,
            "seed": config["seed"],
            "timeout_seconds": config["timeout_seconds"],
            "comparison": config["comparison"],
        }
    evaluation = document.get("evaluation", {})
    if "result_version" in evaluation or "acceptance_version" in evaluation:
        if not module("v4_config").supported_policy(evaluation):
            raise ValueError("Unsupported output agreement policy in the saved configuration")
    tolerance_unversioned = (
        evaluation.get("verdict_status") == "within_tolerance"
        and "acceptance_version" not in evaluation
    )
    if not selects_baseline and (
        document.get("status") == "parity_failed"
        or document.get("rules", {}).get("parity", {}).get("passed") is False
        or (
            (evaluation.get("verdict_status") in ("changed", "unstable") or tolerance_unversioned)
            and result.get("comparison", "engineering") != "quantization"
        )
    ):
        raise ValueError("The saved configuration failed output agreement")
    if variant == "baseline" and not selects_baseline:
        raise BaselineUnavailable(
            "Use a full v2 plan for --variant baseline or omit --variant for a saved execution."
        )
    if type(result.get("batch_size")) is not int or result["batch_size"] < 1:
        raise ValueError("Execution batch_size must be positive")
    if result.get("variant", {}).get("adapter") == "exported_sequence_classification":
        raise ValueError("Exported classifiers are no longer supported")
    module("v4_config").validate_rule_comparison(
        result["variant"], result.get("comparison", "engineering")
    )
    module("v4_config").variant(result["variant"])
    return result


def _python(environment: str) -> str:
    path = Path(environment).expanduser() / "venv/bin/python"
    if not path.is_file():
        raise PinnedEnvironmentMissing("Run benchmark setup for the configured environment profile")
    return str(path)


def offline_report(source: str | Path) -> dict[str, Any]:
    with module("v4_evidence").reference_folder(source) as root:
        reports = module("v4_report")
        status_path = reports.safe(root, "status.json")
        if not status_path.is_file():
            raise ValueError("Missing run status")
        integration = module("cli_integration")
        if reports.safe(root, "requested_plan.json").is_file():
            return integration.report(root, save=False)
        # Only the root ledger is mandatory here. Interrupted child stages can
        # legitimately be missing and must stay inspectable as partial results.
        state = reports.read(status_path)
        status = state.get("status") if isinstance(state, dict) else None
        if not isinstance(status, str) or not status.strip():
            raise ValueError("Invalid run status")
        if status == "completed" and "requested_config_sha256" in state:
            raise ValueError("Missing evaluation plan")
        snapshot = reports.safe(root, "resolved_run.json")
        if snapshot.is_file():
            if "baseline" not in integration.read_snapshot(snapshot).get("config", {}):
                raise ValueError("Missing baseline configuration")
        elif status not in ("running", "failed", "timeout", "interrupted"):
            raise ValueError("Missing run snapshot")
        result = reports.build(root, save=False)
        if {"archive_failed", "invalid_archive_receipt"}.intersection(result.get("errors", ())):
            raise ValueError("Invalid archive receipt")
        integration.check_replayed_status(result, "run")
        return result


def display_report(report: dict[str, Any], source: str | Path) -> dict[str, Any]:
    from .report_view import pick, report_summary, report_view

    path = Path(source).expanduser().resolve()
    identity: dict[str, Any] = {"status": "unavailable"}
    artifacts: dict[str, Any] = {}
    if path.exists():
        with module("v4_evidence").reference_folder(path) as root:
            # A stopped eval may contain a half-written, unregistered stage.
            # Do not reopen its files while rendering the verified report.
            stopped_eval = report.get("report_version") == 1 and report.get("status") in (
                "running",
                "failed",
                "interrupted",
                "timeout",
            )
            snapshots: tuple[str, ...] = ("resolved_run.json", "requested_plan.json")
            if report.get("report_version") == 1:
                snapshots = ("requested_plan.json",)
                if not stopped_eval and "candidate" in report:
                    snapshots = ("candidate/resolved_run.json", *snapshots)
            for name in snapshots:
                if (root / name).is_file():
                    saved = module("cli_integration").read_snapshot(root / name).get("config", {})
                    identity = {"status": "recorded", "variants": {}}
                    for side in ("baseline", "candidate"):
                        if side in saved:
                            spec = saved[side]
                            identity["variants"][side] = {
                                "adapter": spec.get("adapter")
                                if isinstance(spec.get("adapter"), str)
                                else "external",
                                "weights": pick(spec.get("weights"), "repo revision kind"),
                                "requested_execution": pick(
                                    spec.get("execution"),
                                    "runtime dtype attention linear_attention",
                                ),
                            }
                    identity["data"] = pick(saved.get("data"), "repo revision profile") or {
                        "status": "unavailable_in_configuration"
                    }
                    break
            members = set()
            if path.is_file():
                with zipfile.ZipFile(path) as archive:
                    members = set(archive.namelist())
            for name in (
                "report.json",
                "report.md",
                "status.json",
                "requested_plan.json",
                "resolved_run.json",
            ):
                if (root / name).is_file() or name in members:
                    artifacts[name] = (
                        {"archive": str(path), "member": name}
                        if path.is_file()
                        else str(path / name)
                    )
            if path.is_dir() and Path(str(path) + ".zip").is_file():
                artifacts["archive"] = str(path) + ".zip"
    return report_summary(report_view(report, artifacts=artifacts, identity=identity))


def evaluation_destination(output: str, *, quality_only: bool = False) -> Path:
    destination = Path(output).expanduser().resolve()
    if destination.exists():
        raise UsageError("Output directory already exists")
    if any(parent.exists() and not parent.is_dir() for parent in destination.parents):
        raise UsageError("Output parent is not a directory")
    if not quality_only:
        module("process").check_archive_target(destination)
    return destination


def speed_plan(document: dict[str, Any]) -> dict[str, Any]:
    """Reject inference-only plans before setup, quality imports or data discovery."""
    config = validate_plan(document)
    if not config.get("data"):
        raise UsageError(
            "Speed evaluation requires indexed data. Add data.path, data.manifest_sha256 "
            "and the measurement buckets to the baseline config, then rebuild with "
            "gt plan --config <baseline.json> --output <new-plan.json>."
        )
    if config["data"]["manifest_sha256"] == "0" * 64:
        raise UsageError("Replace the placeholder digest with the verified speed manifest SHA256.")
    data = module("v4_data")
    try:
        data._bounds(config["buckets"])
    except data.DataError as error:
        raise UsageError("Correct the speed bucket names and non-overlapping lengths.") from error
    return config


def evaluate(
    path: str | dict[str, Any], output: str, baseline_ref: str | None, setup: bool = False
) -> dict[str, Any]:
    with progress.interruptible():
        document = deepcopy(path) if isinstance(path, dict) else read_document(path)
        cfg = speed_plan(document)
    destination = evaluation_destination(output)
    candidate = cfg.get("candidate", {})
    manifest = candidate.get("execution", {}).get("onnx_artifact")
    if manifest:
        # Fail before paying for baseline. Workers independently verify their own copies.
        graph = module("onnx_artifact")
        try:
            with (
                progress.interruptible(),
                graph.verified_copy(manifest, candidate, _onnx_sizes(cfg)),
            ):
                pass
        except graph.ONNXArtifactError as error:
            raise UsageError(str(error)) from error
    from .model_env import resolve_environment
    from .standard_data import prepare_data

    if document.get("status") == "no_applicable_rules" and baseline_ref is not None:
        raise UsageError("No candidate to compare. Omit --baseline-ref to measure baseline only.")
    if not baseline_ref and document.get("status") == "no_applicable_rules":
        progress.diagnostic(
            "guardrail-tuner: no applicable optimizations; measuring baseline only."
        )
    requested_env = cfg["environment"]
    progress.stage("environment")
    cfg = resolve_environment(cfg, setup=setup)
    progress.stage("data")
    with progress.interruptible():
        cfg = prepare_data(cfg)
    progress.stage("evaluation")
    cfg["mode"] = "search" if "candidate" in cfg else "baseline"
    # Pass the validated snapshot to the isolated interpreter, never re-read the caller's file.
    with tempfile.TemporaryDirectory(prefix="gt-plan-") as tmp:
        snapshot = Path(tmp) / "plan.json"
        resolved = {**document, "config": cfg}
        resolved.pop("_launch_profile", None)
        if isinstance(requested_env, dict):
            resolved["_launch_profile"] = requested_env["profile"]
        with progress.interruptible():
            write_document(snapshot, resolved)
        return _evaluate_worker(snapshot, destination, baseline_ref, cfg)


def _evaluate_worker(
    path: Path, destination: Path, baseline_ref: str | None, cfg: dict[str, Any]
) -> dict[str, Any]:
    events = module("cli_events")
    root = runtime_root()
    command = [
        _python(cfg["environment"]),
        str(root / "tools/u1_cli_worker.py"),
        "eval",
        "--config",
        str(Path(path).expanduser().resolve()),
        "--output",
        str(destination),
    ]
    if baseline_ref:
        command += ["--baseline-ref", str(Path(baseline_ref).expanduser().resolve())]
    with subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
        env={**module("process").child_environment(), "U1_OWNER_PID": str(os.getpid())},
    ) as process:
        assert process.stderr is not None
        diagnostics: list[dict[str, Any]] = []

        def receive(record: dict[str, Any]) -> None:
            safe = events.sanitize(record)
            if safe and safe not in diagnostics:
                diagnostics.append(safe)
                if safe["kind"] == "warning":
                    progress.diagnostic(
                        "guardrail-tuner: progress observation unavailable; run continues."
                    )

        reader = threading.Thread(
            target=drain_diagnostics, args=(process.stderr, receive), daemon=True
        )
        reader.start()
        try:
            deadline = time.monotonic() + cfg["timeout_seconds"]
            while True:
                left = deadline - time.monotonic()
                stall = progress.remaining_stall()
                try:
                    process.wait(timeout=left if stall is None else min(left, stall))
                    break
                except subprocess.TimeoutExpired:
                    if stall is None or left <= stall:
                        raise
                    # New events may have advanced only the stall deadline.
                    progress.check_stall()
        except BaseException as error:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            if isinstance(error, subprocess.TimeoutExpired):
                raise events.NativeFailure(events.error_record(error, phase="unknown")) from error
            raise
        finally:
            reader.join(timeout=2)
    report = destination / "report.json"
    if not report.is_file():
        errors = [d for d in diagnostics if d["kind"] == "error"]
        if errors:
            raise events.NativeFailure(errors[0])
        raise events.NativeFailure(
            events.error_record(code="worker_exit", phase="unknown", returncode=process.returncode)
        )
    with progress.interruptible():
        result = read_document(report)
    if process.returncode and result.get("complete"):
        raise events.NativeFailure(
            events.error_record(code="worker_exit", phase="unknown", returncode=process.returncode)
        )
    return result


class NativeInference:
    def __init__(self, config: dict[str, Any], control: WorkerControl | None = None) -> None:
        if control is None:
            progress.stage("worker_start")
        self.temp = tempfile.TemporaryDirectory(prefix="u1-inference-", dir="/tmp")
        self.runner: PersistentJSONLRunner | None = None
        self.diagnostics: list[dict[str, Any]] = []
        supervised = False
        try:
            path = Path(self.temp.name) / "execution.json"
            write_document(path, config)
            os.chmod(path, 0o600)
            self.runner = PersistentJSONLRunner(
                [
                    _python(config["environment"]),
                    str(runtime_root() / "tools/u1_cli_worker.py"),
                    "infer",
                    "--config",
                    str(path),
                ],
                config["timeout_seconds"] if control is None else 0,
                env={
                    **module("process").child_environment(),
                    "GT_ONNX_STAGING": self.temp.name,
                    "U1_OWNER_PID": str(os.getpid()),
                },
                on_exit=self.temp.cleanup,
                diagnostic_sink=self.receive_diagnostic,
                diagnostic_operations=True,
            )
            if control is not None:
                control.attach(self.runner)
                supervised = True
            ready = self.runner.run({"operation": "load"})
            if ready.get("status") != "ready":
                raise module("cli_events").NativeFailure(ready.get("diagnostic", {}))
            self.metadata = ready.get("metadata", {})
        except WorkerDeadlineExceeded:
            # The HTTP supervisor must be notified before transport cleanup.
            raise
        except BaseException as error:
            # After attach, serve owns cleanup under its shutdown deadline, not the load deadline.
            if not supervised:
                try:
                    self.close()
                except Exception:
                    pass
            if isinstance(error, (module("cli_events").NativeFailure, progress.StallTimeout)):
                raise
            if supervised and isinstance(error, ValueError):
                # The worker can close its JSONL pipe before reporting a startup
                # exception on stderr. Only drain within the original load budget.
                assert control is not None and self.runner is not None
                self.runner.wait_for_startup_diagnostic(control.deadline)
            if self.diagnostics:
                raise self.worker_failure(error) from error
            raise

    def receive_diagnostic(self, record: dict[str, Any]) -> None:
        record = module("cli_events").sanitize(record)
        if record and record["kind"] == "error" and record not in self.diagnostics:
            self.diagnostics.append(record)
            del self.diagnostics[:-8]

    def worker_failure(self, error: BaseException | None = None) -> Any:
        from .jsonl_process import WorkerRequestTimeout

        events = module("cli_events")
        if isinstance(error, WorkerRequestTimeout):
            return events.NativeFailure(error.record)
        records = [events.sanitize(item) for item in self.diagnostics]
        errors = [item for item in records if item and item["kind"] == "error"]
        # A transport EOF must not replace the worker's known original exception.
        primary = next(
            (item for item in errors if item["error_type"] != "UnknownError"),
            errors[-1] if errors else {},
        )
        return events.NativeFailure(primary)

    def predict(self, inputs: list[Any], *, quality: bool = False) -> list[dict[str, Any]]:
        assert self.runner is not None
        try:
            result = self.runner.run(
                {"operation": "predict", "inputs": inputs, **({"quality": True} if quality else {})}
            )
        except ValueError as error:
            try:
                self.close()
            except Exception:
                pass
            if self.diagnostics:
                raise self.worker_failure(error) from error
            raise
        if result.get("status") == "invalid_input":
            raise InputRejected()
        if result.get("status") != "passed":
            raise module("cli_events").NativeFailure(result.get("diagnostic", {}))
        values = result.get("outputs")
        if not isinstance(values, list) or len(values) != len(inputs):
            raise module("cli_events").NativeFailure(
                module("cli_events").error_record(code="worker_response", phase="inference")
            )
        self.metadata = result.get("metadata", self.metadata)
        return values

    def rule_report(self) -> dict[str, Any] | None:
        evidence = self.metadata.get("team_rules")
        if not isinstance(evidence, dict):
            return None
        return {
            key: deepcopy(evidence[key])
            for key in ("applied", "skipped", "already_active")
            if key in evidence
        }

    def close(self) -> None:
        if self.runner is not None:
            self.runner.close()
        else:
            self.temp.cleanup()


def run_native(config: dict[str, Any], inputs: list[Any]) -> dict[str, Any]:
    runtime = load_native(config)
    try:
        result = {
            "outputs": runtime.predict(inputs),
            "metadata": runtime.metadata,
            "quality_evaluated": False,
        }
    except BaseException:
        try:
            runtime.close()
        except Exception:
            pass
        raise
    else:
        try:
            runtime.close()
        except Exception as error:
            runner = getattr(runtime, "runner", None)
            events = module("cli_events")
            raise events.NativeFailure(
                events.error_record(
                    error,
                    phase="shutdown",
                    returncode=runner.process.poll() if runner is not None else None,
                )
            ) from error
        return result


def serve_native(
    config: dict[str, Any],
    port: int,
    *,
    host: str = "127.0.0.1",
    queue_size: int = 8,
    timeout: float = 30,
    inference_timeout: float = 30,
    load_timeout: float = 600,
    warmup_text: str | None = None,
) -> None:
    spec = config["variant"]
    chat = ChatAPI(
        model_id=spec.get("weights", {}).get("repo", "guardrail"),
        messages=module("messages").messages,
        response=module("contracts").validate_response,
    )
    serve_http(
        lambda control: load_native(config, control),
        port,
        allow_messages=True,
        chat=chat,
        host=host,
        queue_size=queue_size,
        timeout=timeout,
        inference_timeout=inference_timeout,
        load_timeout=load_timeout,
        warmup_text=warmup_text,
    )


def load_native(config: dict[str, Any], control: WorkerControl | None = None) -> Any:
    return NativeInference(config, control)
