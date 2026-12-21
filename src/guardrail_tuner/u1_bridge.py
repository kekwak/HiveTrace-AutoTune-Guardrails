"""Checkout-only orchestration; model runtimes stay in their pinned environments."""

import importlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import zipfile
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from typing import Any

from .chat_api import ChatAPI, InputRejected
from .jsonl_process import PersistentJSONLRunner, WorkerDeadlineExceeded, drain_diagnostics
from .serve_process import LocalInference, WorkerControl
from .serving import serve_http


class CheckoutRequired(ValueError):
    pass


class PinnedEnvironmentMissing(ValueError):
    pass


class BaselineUnavailable(ValueError):
    """A standalone execution has no separate baseline to select."""


def checkout() -> Path:
    root = Path(__file__).resolve().parents[2]
    if not (root / "tools/benchmark.py").is_file() or not (root / "u1_benchmark").is_dir():
        raise CheckoutRequired(
            "U1 commands require a repository checkout; use its documented entry point"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def module(name: str) -> Any:
    checkout()
    return importlib.import_module("u1_benchmark." + name)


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


def make_plan(raw: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    if raw.get("candidate") is not None or raw.get("mode", "baseline") != "baseline":
        raise ValueError("plan --config requires a baseline-only U1 configuration")
    config = module("v4_config").validate_config(raw)
    family = config["baseline"]["adapter"]
    proposal = module("rule_capabilities").propose(
        config["baseline"],
        metadata["rule_features"],
        config["comparison"],
        config["batch_sizes_by_bucket"],
        config["buckets"],
    )
    if proposal is None:
        return {
            "plan_version": 2,
            "status": "needs_inference_contract",
            "missing": ["team_rule_capabilities"],
            "config": config,
        }
    candidate = deepcopy(config["baseline"])
    candidate["execution"]["rules"] = proposal["rules"]
    if family == "halo" and "c7" in proposal["rules"]:
        candidate["execution"]["linear_attention"] = "fla"
    checked = module("v4_config").validate_config(
        {**config, "mode": "smoke", "candidate": candidate}
    )
    checked["mode"] = "search"
    return {
        "plan_version": 2,
        "status": "unverified" if proposal["rules"] else "no_applicable_rules",
        "config": checked,
        "rules": proposal,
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
        raise ValueError("Complete the native inference contract before eval")
    if execution_variant is None and document.get("status") == "no_applicable_rules":
        raise ValueError("No applicable rules; eval would compare unchanged configurations")
    config = deepcopy(document["config"])
    candidate = config.get("candidate")
    if not isinstance(candidate, dict):
        raise ValueError("Plan must contain a complete candidate")
    config.pop("baseline_ref", None)
    config["mode"] = "smoke"
    config["pilot"] = False
    # Historical Nandi plans predate the C12 exclusion. Check their original
    # scope below, but never validate the retired rule as executable for baseline.
    runtime = candidate.get("execution", {})
    if not isinstance(runtime, dict):
        raise ValueError("Invalid candidate execution")
    saved_rules = runtime.get("rules", [])
    if (
        execution_variant == "baseline"
        and candidate.get("adapter") == "nandi_generation"
        and runtime.get("runtime") == "eager"
        and saved_rules == ["c12"]
    ):
        runtime.pop("rules")
    checked = module("v4_config").validate_config(config)
    declared = document.get("rules", {}).get("applicability")
    if declared is not None:
        caps = module("rule_capabilities")
        spec = checked["candidate"]
        cap = caps.capability(spec["adapter"])
        if (
            cap is None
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
                bucket not in checked["buckets"]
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
    if execution_variant == "baseline":
        del checked["candidate"]
    return checked


def read_document(path: str) -> dict[str, Any]:
    return _parse_document(Path(path).expanduser().read_text(encoding="utf-8"))


def _parse_document(text: str) -> dict[str, Any]:
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


class PresetUnavailable(ValueError):
    """No unambiguous, pinned native contract for a positional model ID."""


def _preset_documents(root: Path) -> dict[Path, dict[str, Any]]:
    """Read committed regular JSON files from one tree, never from the working copy."""
    git = ["git", "--git-dir=.git", "--no-replace-objects"]
    entries = []
    try:
        tree = subprocess.check_output(
            [*git, "ls-tree", "-z", "HEAD:configs/v4"], cwd=root, stderr=subprocess.DEVNULL
        )
        for record in tree.split(b"\0"):
            if not record:
                continue
            info, name = record.split(b"\t", 1)
            mode, kind, oid = info.split()
            if mode in (b"100644", b"100755") and kind == b"blob" and name.endswith(b".json"):
                entries.append((root / "configs/v4" / os.fsdecode(name), oid))
        # Read the exact object IDs even if HEAD changes after ls-tree.
        blobs = subprocess.check_output(
            [*git, "cat-file", "--batch"],
            input=b"".join(oid + b"\n" for _, oid in entries),
            cwd=root,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PresetUnavailable("Automatic preset selection requires a Git checkout") from exc

    stream = BytesIO(blobs)
    documents = {}
    for path, oid in entries:
        header = stream.readline().split()
        if len(header) != 3 or header[:2] != [oid, b"blob"] or not header[2].isdigit():
            raise PresetUnavailable("Invalid Git preset object")
        size = int(header[2])
        content = stream.read(size)
        if len(content) != size or stream.read(1) != b"\n":
            raise PresetUnavailable("Incomplete Git preset object")
        documents[path] = _parse_document(content.decode("utf-8"))
    if stream.read(1):
        raise PresetUnavailable("Unexpected Git preset data")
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
    tolerance_unversioned = evaluation.get("verdict_status") == "within_tolerance" and (
        type(evaluation.get("result_version")) is not int
        or evaluation["result_version"] != 6
        or type(evaluation.get("acceptance_version")) is not int
        or evaluation["acceptance_version"] != 1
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
        if result.get("comparison", "engineering") not in {
            "engineering",
            "parameter",
            "quantization",
        }:
            raise ValueError("Unknown comparison class")
        if result["variant"]["execution"].get("rules"):
            raise ValueError("Exported classifiers execute the saved artifact without native rules")
        if base is None:
            raise ValueError("Artifact document location is required")
        for field in ("weights", "tokenizer"):
            source = result["variant"][field]
            path = (base / source["path"]).resolve()
            if not path.is_relative_to(base.resolve()):
                raise ValueError("Export artifact must stay inside its output directory")
            source["path"] = str(path)
        return result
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
        if (root / "requested_plan.json").is_file():
            return module("cli_integration").report(root, save=False)
        return module("v4_report").build(root, save=False)


def display_report(report: dict[str, Any], source: str | Path) -> dict[str, Any]:
    from .report_view import pick, report_summary, report_view

    path = Path(source).expanduser().resolve()
    identity: dict[str, Any] = {"status": "unavailable"}
    artifacts: dict[str, Any] = {}
    if path.exists():
        with module("v4_evidence").reference_folder(path) as root:
            for name in ("candidate/resolved_run.json", "resolved_run.json", "requested_plan.json"):
                if (root / name).is_file():
                    saved = read_document(str(root / name)).get("config", {})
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
            observations: list[dict[str, Any]] = []
            for job_file in sorted(root.rglob("jobs/*/job.json")):
                result_file = job_file.with_name("result.json")
                if not result_file.is_file():
                    continue
                job = read_document(str(job_file))
                metadata = read_document(str(result_file)).get("metadata", {})
                actual = pick(metadata, "backend_actual attention linear_attention dtype")
                if actual:
                    entry = {**pick(job, "variant bucket batch_size"), **actual}
                    if entry not in observations:
                        observations.append(entry)
            identity["observed_execution"] = observations or {"status": "unavailable"}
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


def evaluate(path: str, output: str, baseline_ref: str | None) -> dict[str, Any]:
    events = module("cli_events")
    events.stage("environment")
    document = read_document(path)
    cfg = validate_plan(document)
    root = checkout()
    destination = Path(output).expanduser().resolve()
    module("process").check_archive_target(destination)
    if destination.exists():
        raise ValueError("Output directory already exists")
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
        env=module("process").child_environment(),
    ) as process:
        assert process.stderr is not None
        diagnostics: list[dict[str, Any]] = []

        def receive(record: dict[str, Any]) -> None:
            safe = events.sanitize(record)
            if safe and safe not in diagnostics:
                diagnostics.append(safe)
                if safe["kind"] == "warning":
                    print(
                        "guardrail-tuner: progress observation unavailable; run continues.",
                        file=sys.stderr,
                    )

        reader = threading.Thread(
            target=drain_diagnostics, args=(process.stderr, receive), daemon=True
        )
        reader.start()
        try:
            process.wait(timeout=cfg["timeout_seconds"])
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
    return read_document(str(report))


class NativeInference:
    def __init__(self, config: dict[str, Any], control: WorkerControl | None = None) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="u1-inference-")
        self.runner: PersistentJSONLRunner | None = None
        self.diagnostics: list[dict[str, Any]] = []
        try:
            path = Path(self.temp.name) / "execution.json"
            write_document(path, config)
            os.chmod(path, 0o600)
            self.runner = PersistentJSONLRunner(
                [
                    _python(config["environment"]),
                    str(checkout() / "tools/u1_cli_worker.py"),
                    "infer",
                    "--config",
                    str(path),
                ],
                config["timeout_seconds"] if control is None else 0,
                env=module("process").child_environment(),
                diagnostic_sink=self.diagnostics.append,
            )
            if control is not None:
                control.attach(self.runner)
            ready = self.runner.run({"operation": "load"})
            if ready.get("status") != "ready":
                raise module("cli_events").NativeFailure(ready.get("diagnostic", {}))
            self.metadata = ready.get("metadata", {})
        except WorkerDeadlineExceeded:
            # The HTTP supervisor must be notified before transport cleanup.
            raise
        except BaseException as error:
            try:
                self.close()
            except Exception:
                pass
            if self.diagnostics and not isinstance(error, module("cli_events").NativeFailure):
                raise self.worker_failure() from error
            raise

    def worker_failure(self) -> Any:
        events = module("cli_events")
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
                raise self.worker_failure() from error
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
        runtime.close()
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
    chat = None
    if spec["adapter"] != "exported_sequence_classification":
        chat = ChatAPI(
            model_id=spec.get("weights", {}).get("repo", "guardrail"),
            messages=module("messages").messages,
            response=module("contracts").validate_response,
        )
    serve_http(
        lambda control: load_native(config, control),
        port,
        allow_messages=chat is not None,
        chat=chat,
        host=host,
        queue_size=queue_size,
        timeout=timeout,
        inference_timeout=inference_timeout,
        load_timeout=load_timeout,
        warmup_text=warmup_text,
    )


def load_native(config: dict[str, Any], control: WorkerControl | None = None) -> Any:
    if config["variant"]["adapter"] == "exported_sequence_classification":
        if control is not None:
            return LocalInference(config, control)
        from .exported_classifier import ExportedClassifier

        return ExportedClassifier(config)
    return NativeInference(config, control)
