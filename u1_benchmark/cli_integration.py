"""One CLI evaluation delegates every measurement to the existing U1 runner."""

import json
import time
from copy import deepcopy
from pathlib import Path

from . import cli_events
from .core import digest, read, write
from .process import check_archive_target, finish_archive
from .v4_privacy import public_config


def report(directory, *, save=True):
    from .v4_report import build, onnx_summary

    root = Path(directory)
    state = read(root / "status.json")
    result = {
        "report_version": 1,
        "status": state["status"],
        "quality_evaluated": False,
        "comparison_design": "unpaired_reference",
        "complete": False,
        "baseline_reused": state["baseline_reused"],
        "stages": state["stages"],
        "requested_config_sha256": state["requested_config_sha256"],
    }
    # CLI --quality is a separate paired report added after the speed ZIP.
    # Older native runs can lack a stage list, so also check the requested inputs.
    requested = root / "requested_plan.json"
    native_quality = (root / "quality/resolved_run.json").is_file() or any(
        stage["name"] == "quality" for stage in state["stages"]
    )
    if requested.is_file():
        config = read(requested).get("config", {})
        native_quality |= bool(config.get("quality_data"))
        graph = onnx_summary(config)
        if graph:
            result["onnx"] = graph
    for name in ("baseline", "candidate", "quality"):
        target = root / name
        if name == "quality" and not native_quality and requested.is_file():
            continue
        if (target / "status.json").is_file():
            result[name] = build(target, save=False)
    candidate = result.get("candidate", {})
    if candidate:
        if result.get("onnx") and candidate.get("complete") and not candidate.get("onnx"):
            raise ValueError("Missing ONNX evidence in completed candidate")
        if candidate.get("onnx"):
            if result.get("onnx") and (
                candidate["onnx"]["inventory_sha256"] != result["onnx"]["inventory_sha256"]
            ):
                raise ValueError("ONNX identity differs from request")
            result["onnx"] = candidate["onnx"]
        result.update(
            status=candidate["status"],
            complete=candidate["complete"],
            cells=candidate["cells"],
            verdict_status=candidate["verdict_status"],
            speed_status=candidate["speed_status"],
            memory_status=candidate["memory_status"],
        )
        for key in (
            "result_version",
            "acceptance_version",
            "coverage",
            "excluded_cells",
            "all_cells_faster",
            "all_cells_meet_threshold",
            "all_available_cells_faster",
            "all_available_cells_meet_threshold",
        ):
            if candidate.get("result_version") == 6 and key in candidate:
                result[key] = deepcopy(candidate[key])
    elif result.get("baseline") and state.get("baseline_only"):
        baseline = result["baseline"]
        result.update(
            baseline_only=True,
            comparison_design="baseline_only",
            **{
                key: deepcopy(baseline[key])
                for key in (
                    "status",
                    "complete",
                    "cells",
                    "speed_status",
                    "memory_status",
                    "result_version",
                    "acceptance_version",
                    "coverage",
                    "excluded_cells",
                )
                if key in baseline
            },
        )
        # The native baseline report includes self-agreement diagnostics. Retain
        # those in the nested evidence, not as an optimization comparison.
        for cell in result.get("cells", {}).values():
            for key in ("verdicts", "verdict_status", "faster"):
                cell.pop(key, None)
    result["rule_evidence"] = []
    for path in sorted(root.glob("*/jobs/*/result.json")):
        saved = read(path)
        backend = saved.get("backend_proof")
        proof = backend.get("team_rules") if isinstance(backend, dict) else None
        if not isinstance(proof, dict):
            continue
        job = read(path.parent / "job.json")
        result["rule_evidence"].append(
            {
                **{
                    key: job[key]
                    for key in ("variant", "bucket", "batch_size", "stage")
                    if key in job
                },
                **{
                    key: proof[key]
                    for key in (
                        "requested",
                        "applied",
                        "already_active",
                        "skipped",
                        "compile_count",
                        "capture_count",
                        "graph_policy",
                        "observed_scopes",
                        "target",
                    )
                    if key in proof
                },
            }
        )
    quality = result.get("quality", {}).get("quality", {})
    if (native_quality or "quality" in result) and not result.get("quality", {}).get("complete"):
        result.update(complete=False)
        if result.get("result_version") != 6 or result["status"] not in ("rejected", "partial_oom"):
            result["status"] = "incomplete"
    result["quality_evaluated"] = quality.get("quality_evaluated", False)
    if quality.get("quality_by_batch_size") and not result.get("baseline_only"):
        result["team_quality"] = team_quality(root / "quality", quality)
    if state["status"] in ("failed", "timeout", "interrupted"):
        result.update(status=state["status"], complete=False, error_type=state.get("error_type"))
    if save:
        write(root / "report.json", result)
        lines = [
            "# CLI evaluation",
            "",
            "Status: " + result["status"],
            *(
                ["External ONNX: provenance_unverified; no automatic approval."]
                if result.get("onnx")
                else []
            ),
            "Comparison: baseline only; no candidate."
            if result.get("baseline_only")
            else "Comparison: unpaired reference; no independent replication.",
            "Quality evaluated: " + str(result["quality_evaluated"]),
            "",
            "Cell | Status | Baseline p95 ms"
            if result.get("baseline_only")
            else "Cell | Status | Baseline p95 ms | Candidate p95 ms",
            "--- | --- | ---" if result.get("baseline_only") else "--- | --- | --- | ---",
        ]
        for key, value in result.get("cells", {}).items():
            p95 = value.get("p95", {})
            line = f"{key} | {value['status']} | {p95.get('baseline_ms', '-')}"
            if not result.get("baseline_only"):
                line += f" | {p95.get('candidate_ms', '-')}"
            lines.append(line)
        (root / "report.md").write_text("\n".join(lines) + "\n")
    return result


def team_quality(directory, summary):
    """Adapt verified public predictions, never reopen the labeled source texts."""
    from guardrail_tuner.quality import Prediction, QualityRow, compare_predictions

    resolved = read(directory / "resolved_run.json")
    mapping = resolved["config"]["label_mapping"]
    if set(mapping["labels"]) != {"safe", "unsafe"}:
        return {"status": "not_applicable", "reason": "explicit_safe_unsafe_mapping_required"}
    rows = [
        QualityRow(r["id"], "", mapping["targets"][r["target"]], r.get("slices", {}))
        for r in resolved["quality_rows"]
    ]
    pairs = {}
    for path in sorted((directory / "jobs").glob("*/result.json")):
        value = read(path)
        job = value.get("job", read(path.parent / "job.json"))
        if job["stage"] != "quality" or value.get("status") != "passed":
            continue
        predictions = [
            json.loads(line)
            for line in (path.parent / "predictions.jsonl").read_text().splitlines()
        ]
        converted = []
        for item in predictions:
            passed = item["status"] == "passed"
            converted.append(
                Prediction(
                    item["id"],
                    "ok"
                    if passed
                    else "over_limit"
                    if item["status"] == "over_limit"
                    else "inference_error",
                    mapping["verdicts"][item["score"]["label"]] if passed else None,
                )
            )
        pairs.setdefault(str(job["quality_batch_size"]), {})[job["variant"]] = converted
    results = {}
    for size, sides in pairs.items():
        comparison = summary["quality_by_batch_size"][size].get("baseline_to_candidate", {})
        if set(sides) != {"baseline", "candidate"} or comparison.get("status", "").startswith(
            "blocked_"
        ):
            results[size] = {"status": "unavailable"}
        else:
            results[size] = compare_predictions(rows, sides["baseline"], sides["candidate"])
    return {"status": "evaluated", "by_batch_size": results, "quality_preserved": None}


def evaluate(document, output, baseline_ref=None, *, runner=None):
    from .v4_config import validate_config
    from .v4_evidence import immutable
    from .v4_runner import run

    baseline_only = document.get("status") == "no_applicable_rules"
    if document.get("status") == "needs_inference_contract":
        raise ValueError("Evaluation requires an applicable native optimization plan")
    if baseline_only:
        from guardrail_tuner.u1_bridge import validate_plan

        # Validate the original declaration and candidate before discarding it.
        # A status edit alone must never turn a comparison into a baseline run.
        cfg = validate_plan(document)
        if "candidate" in cfg:
            raise ValueError("A no_applicable_rules plan cannot contain an optimization")
        if baseline_ref is not None:
            raise ValueError("Baseline-only evaluation does not accept baseline-ref")
    else:
        cfg = deepcopy(document["config"])
    runner = runner or run
    root = Path(output).resolve()
    check_archive_target(root)
    cfg.pop("baseline_ref", None)
    cfg["pilot"] = False
    public = public_config(cfg)
    root.mkdir(parents=True, exist_ok=False)
    # Retain the exact launch contract even if the outer worker is killed mid-run.
    private = root / ".private"
    private.mkdir(mode=0o700)
    write(private / "evaluated_plan.json", document)
    external_reference = baseline_ref is not None
    state = {
        "status": "running",
        "baseline_reused": False,
        "stages": [],
        "requested_config_sha256": digest(cfg),
    }
    if baseline_only:
        state["baseline_only"] = True
    write(root / "status.json", state)
    # The local plan is executable and may contain user annotations and secrets.
    # Archive the measurement config, not arbitrary caller-supplied plan metadata.
    immutable(root / "requested_plan.json", {"plan_version": 2, "config": public})
    deadline = time.monotonic() + cfg["timeout_seconds"]

    def stage(name, config):
        cli_events.stage(name)
        remaining = int(deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError("Evaluation deadline exhausted")
        config["timeout_seconds"] = remaining
        value = runner(validate_config(config), root / name)
        if name == "candidate" and external_reference:
            evidence = value.get("reference_compatibility")
            state["baseline_reused"] = (
                isinstance(evidence, dict) and evidence.get("status") == "compatible"
            )
        record = {"name": name, "status": value["status"]}
        state["stages"].append(record)
        if value.get("archive_status") == "failed":
            # A failed status write can leave successful measurements on disk.
            # The runner's return value is authoritative for packaging failures.
            record["archive_status"] = "failed"
            state.update(
                status=value["status"]
                if value["status"] in ("timeout", "interrupted")
                else "failed",
                error_type=value.get("error_type") or value.get("archive_error_type", "OSError"),
            )
            raise OSError("Stage archive unavailable")
        write(root / "status.json", state)
        return value

    try:
        if baseline_ref is None:
            baseline = deepcopy(cfg)
            baseline.pop("candidate", None)
            baseline["mode"] = "baseline"
            if stage("baseline", baseline)["status"] not in (
                "baseline_complete",
                "baseline_partial_oom",
            ):
                raise ValueError("Baseline did not complete; candidate was not started")
            baseline_ref = root / "baseline"
        if not baseline_only:
            candidate = {**cfg, "mode": "search", "baseline_ref": str(baseline_ref)}
            stage("candidate", candidate)
        if cfg.get("quality_data"):
            quality = {**cfg, "mode": "quality"}
            quality.pop("data", None)
            stage("quality", quality)
        state["status"] = "completed"
    except BaseException as error:
        cli_events.failure(error)
        if state["status"] == "running":
            state.update(
                status="timeout"
                if isinstance(error, TimeoutError)
                else "interrupted"
                if isinstance(error, KeyboardInterrupt)
                else "failed",
                error_type=type(error).__name__,
            )
    finally:
        write(root / "status.json", state)
        try:
            cli_events.stage("report")
            result = report(root)
        except Exception as error:
            cli_events.failure(error)
            result = {**state, "report_error_type": type(error).__name__, "complete": False}
            write(root / "report.json", result)
        evaluation = {
            "verdict_status": result.get("verdict_status", "incomplete"),
            "status": result["status"],
        }
        if result.get("result_version") == 6:
            evaluation.update(result_version=6, acceptance_version=1)
        write(
            private / "evaluated_plan.json",
            {
                **document,
                "evaluation": evaluation,
            },
        )
        cli_events.stage("archive")
        if not finish_archive(root, state, root / "status.json"):
            # finish_archive's status write is best effort. Do not re-read a stale
            # success after an I/O failure: persist the failure or fail the worker.
            write(root / "status.json", state)
            result = report(root)
            evaluation["status"] = result["status"]
            write(private / "evaluated_plan.json", {**document, "evaluation": evaluation})
    return result


def inference_indices(adapter, guard, inputs, limit):
    """Only explicit input rejection is recoverable; adapter/runtime defects stay fatal."""
    from .messages import UnsupportedInput, messages

    if not isinstance(inputs, list) or not inputs:
        return None
    try:
        for item in inputs:
            messages(item)
    except (ValueError, TypeError):
        return None
    indices = []
    for item in inputs:
        try:
            index = guard.call(adapter.index, item)
        except UnsupportedInput:
            return None
        if not isinstance(index, dict):
            raise ValueError("Invalid native index")
        if index.get("supported") is False:
            return None
        length = index.get("total_tokens")
        if type(length) is not int:
            raise ValueError("Invalid native input length")
        if not 0 < length <= limit:
            return None
        indices.append(index)
    return indices


def infer_session(config, stream, output, directory):
    import json
    import time

    from .precision import PrecisionGuard
    from .v4_adapters import load_adapter
    from .v4_evidence import check_requested_lock, configure_gpu
    from .v4_worker import responses, safe_metadata

    adapter = None
    proven_shapes = set()

    def metadata():
        if not bounded_ort:
            return safe_metadata(adapter)
        # Project before copying: proof trees and eval inventories can exceed transport limits.
        keys = (
            "precision",
            "backend",
            "backend_requested",
            "backend_actual",
            "variant_sha256",
            "dtype",
            "attention",
            "linear_attention",
            "labels",
            "batch_policy",
            "ort_profile_active_during_latency",
            "prepared_compile_count",
            "ort_evidence",
        )
        result = {k: adapter.metadata[k] for k in keys if k in adapter.metadata}
        ort = adapter.metadata.get("ort", {})
        result["ort"] = {
            k: ort[k]
            for k in ("providers", "cpu_policy", "original_encoder_retained", "checked_shape_count")
            if k in ort
        }
        artifact = ort.get("onnx_artifact")
        if artifact is not None:
            external = artifact["external_data"]
            result["ort"]["onnx_artifact"] = {
                "sha256": artifact["sha256"],
                "size_bytes": artifact["size_bytes"],
                "external_data_count": len(external),
                "external_data_size_bytes": sum(v["size_bytes"] for v in external),
                "external_data_sha256": digest(external),
            }
        return deepcopy(result)

    try:
        for operation, line in enumerate(stream, 1):
            request = json.loads(line)
            started = time.monotonic()
            operation = request.get("diagnostic_operation", operation)

            def stage(phase):
                cli_events.operation_stage(operation, phase, started)

            if request.get("operation") == "load":
                stage("load")
                if adapter is not None:
                    raise ValueError("Runtime already loaded")
                check_requested_lock(config)
                configure_gpu(config["environment"])
                variant = config["variant"]
                bounded_ort = (
                    variant.get("adapter") in ("gliner", "hf_sequence_classification")
                    and variant.get("execution", {}).get("runtime") == "ort"
                )
                adapter = load_adapter(variant, directory)
                if bounded_ort:
                    adapter._ort_inference = True
                if callable(getattr(adapter, "set_graph_policy", None)):
                    adapter.set_graph_policy("single")
                guard = PrecisionGuard(adapter, required=variant["adapter"] == "laya")
                check_device = getattr(adapter, "check_device", guard.check)
                guard.call(check_device)
                value = {"status": "ready", "metadata": metadata()}
            elif request.get("operation") == "predict" and adapter is not None:
                stage("validation")
                inputs = request.get("inputs")
                if not isinstance(inputs, list) or not inputs:
                    raise ValueError("Expected nonempty input list")
                guard.call(check_device)
                if request.get("quality") is True:
                    if len(inputs) != 1:
                        raise ValueError("Quality requests require batch size 1")
                    index = guard.call(adapter.index, inputs[0])
                    if index["total_tokens"] > adapter.limit:
                        stage("complete")
                        output.write(
                            json.dumps({"status": "passed", "outputs": [{"status": "over_limit"}]})
                            + "\n"
                        )
                        output.flush()
                        continue
                    all_indices = [index]
                else:
                    all_indices = inference_indices(
                        adapter, guard, inputs, config["variant"]["preparation"]["limit"]
                    )
                    if all_indices is None:
                        stage("complete")
                        output.write(json.dumps({"status": "invalid_input"}) + "\n")
                        output.flush()
                        continue
                batches = [
                    inputs[i : i + config["batch_size"]]
                    for i in range(0, len(inputs), config["batch_size"])
                ]
                single_graph = getattr(
                    adapter, "graph_policy", None
                ) == "single" and "u1" in getattr(adapter, "requested", ())
                if not single_graph:
                    stage("preparation")
                    guard.call(adapter.prepare_batch_backend, batches)
                answers = []
                for offset, batch in zip(range(0, len(inputs), config["batch_size"]), batches):
                    # A single resident CUDA graph must be prepared just before its batch.
                    if single_graph:
                        stage("preparation")
                        guard.call(adapter.prepare_batch_backend, [batch])
                    stage("validation")
                    guard.call(check_device)
                    indices = all_indices[offset : offset + len(batch)]
                    shape = (len(batch), max(item["total_tokens"] for item in indices))
                    if shape not in proven_shapes:
                        stage("preflight")
                        guard.call(adapter.prove_batch_backend, batch)
                        proven_shapes.add(shape)
                    stage("inference")
                    answers.extend(
                        responses(guard.call(adapter.verify_batch, batch, indices), len(batch))
                    )
                    stage("validation")
                    guard.call(check_device)
                value = {"status": "passed", "outputs": answers, "metadata": metadata()}
            else:
                raise ValueError("Unexpected native worker operation")
            stage("complete")
            output.write(json.dumps(value, allow_nan=False) + "\n")
            output.flush()
    except BaseException as error:
        diagnostic = cli_events.failure(error)
        output.write(
            json.dumps(
                {
                    "status": "failed",
                    "error_type": diagnostic["error_type"],
                    "diagnostic": diagnostic,
                }
            )
            + "\n"
        )
        output.flush()
    finally:
        if adapter is not None:
            adapter.close()
