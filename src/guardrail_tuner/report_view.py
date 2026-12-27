"""User-facing projection of saved reports, with no runtime or data dependencies."""

import math
from copy import deepcopy
from typing import Any, TypeGuard


def pick(value: Any, fields: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {key: deepcopy(value[key]) for key in fields.split() if key in value}


def plan_view(document: dict[str, Any], output: str | None) -> dict[str, Any]:
    """Describe a proposal without replacing its executable configuration."""
    config = document.get("config", {})
    baseline = config.get("baseline", {})
    proposal = document.get("rules", {})
    graph = (config.get("candidate") or {}).get("execution", {}).get("onnx_artifact")
    descriptions = {
        "c7": ("FLA linear attention", "Model metadata declares linear-attention layers."),
        "c12": (
            "Fuse linear projections",
            "Non-generation task; compatible projections must be verified at runtime.",
        ),
        "c8": (
            "Cache relative-position projections",
            "Model metadata declares relative attention.",
        ),
        "c3": ("Restricted label head", "Compute the two native label logits, preserving softcap."),
        "c4": (
            "Safe-token early stop",
            "Native greedy generation; stop after its first safe token.",
        ),
        "c9": ("Precast linear weights", "Native SDK AMP copies; parameter comparisons only."),
        "c13": ("Single-token forward", "One greedy token with native logits processors."),
        "u4": ("torch.compile", "Compile the adapter's native tensor computation boundary."),
        "u1": (
            "CUDA Graphs",
            "Replay is limited to the adapter's declared CUDA batch=1 shapes.",
        ),
    }
    return {
        "view_version": 1,
        **pick(document, "plan_version status missing comparison_design quality_evaluated"),
        "model": pick(baseline.get("weights"), "repo path revision"),
        "adapter": deepcopy(baseline.get("adapter")),
        **({"onnx": pick(graph, "sha256 size_bytes")} if graph else {}),
        "baseline_execution": pick(
            baseline.get("execution"), "runtime dtype attention sdpa_backend linear_attention"
        ),
        "proposed_optimizations": [
            {
                "id": rule,
                "name": descriptions.get(rule, (rule, ""))[0],
                "reason": descriptions.get(rule, (rule, "Runtime verification required."))[1],
            }
            for rule in proposal.get("rules", [])
        ],
        "skipped": deepcopy(proposal.get("skipped", {})),
        "applicability": deepcopy(proposal.get("applicability", {})),
        "warnings": deepcopy(proposal.get("warnings", [])),
        "requirements": deepcopy(proposal.get("requires", [])),
        "speed_data_declared": bool(config.get("data")),
        "measurement" if config.get("data") else "inference_scope": pick(
            config, "mode comparison buckets batch_sizes_by_bucket pilot seed timeout_seconds"
        ),
        "plan_file": output,
        "available_variants": ["baseline", "candidate"]
        if "candidate" in config and document.get("status") != "no_applicable_rules"
        else ["baseline"]
        if baseline
        else [],
        "notes": [
            "External ONNX: comparison only. Weight provenance is not verified."
            if graph
            else "No applicable optimization rules; only baseline is available."
            if document.get("status") == "no_applicable_rules"
            else (
                "Rules wrap the baseline execution; applicability and speedup are not yet verified."
            ),
            (
                "The saved plan contains the full executable configuration; this view does not."
                if output
                else "No plan file saved. Use --output to save the executable configuration."
            ),
        ],
    }


def finite(value: Any) -> TypeGuard[int | float]:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def agreement(value: dict[str, Any]) -> dict[str, Any]:
    result = pick(
        value,
        "status n total common_n single_unique_n batch_unique_n coverage "
        "changed_count changed_fraction unstable_count unstable_fraction "
        "max_abs_score_delta directions verdict_status quality_preserved within_tolerance "
        "changed_fraction_ci95 max_changed_fraction",
    )
    if isinstance(value.get("unstable_ids"), list):
        result["unstable_count"] = len(value["unstable_ids"])
    return result


def quality_view(value: dict[str, Any]) -> dict[str, Any]:
    """Project only aggregate quality fields; predictions and ID lists never enter the view."""
    result = pick(
        value,
        "quality_status quality_evaluated quality_preserved quality_complete "
        "quality_batch_sizes status reason errors",
    )
    for field in ("quality_by_batch_size", "quality_single_to_batch"):
        if field not in value:
            continue
        result[field] = {}
        for size, cell in value[field].items():
            if field == "quality_single_to_batch":
                result[field][size] = {side: quality_comparison(v) for side, v in cell.items()}
                continue
            projected = pick(cell, "quality_batch_size batch_size status")
            projected["variants"] = {}
            for side, v in cell.get("variants", {}).items():
                item = pick(v, "status total quality_evaluated batch_count actual_batch_sizes")
                item["quality"] = quality_metrics(v.get("quality", {}))
                item["repeat_stability"] = agreement(v.get("repeat_stability", {}))
                projected["variants"][side] = item
            if "baseline_to_candidate" in cell:
                projected["baseline_to_candidate"] = quality_comparison(
                    cell["baseline_to_candidate"]
                )
            result[field][size] = projected
    return result


def quality_metrics(value: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "total evaluated coverage failures confusion_matrix per_class accuracy macro_f1 "
        "undefined_f1_labels fpr fnr negative_n positive_n"
    )
    return {
        **pick(value, "status quality_preserved"),
        "overall": pick(value.get("overall"), fields),
        "slices": {
            name: {label: pick(metrics, fields) for label, metrics in groups.items()}
            for name, groups in value.get("slices", {}).items()
        },
    }


def quality_comparison(value: dict[str, Any]) -> dict[str, Any]:
    result = agreement(value)
    for side in ("left_quality", "right_quality"):
        if side in value:
            result[side] = quality_metrics(value[side])
    return result


def maximum(records: list[dict[str, Any]], path: tuple[str, ...], field: str) -> dict[str, Any]:
    values, statuses = [], []
    for record in records:
        node = record
        for part in path:
            node = node.get(part, {}) if isinstance(node, dict) else {}
        if node.get("status") == "not_applicable":
            continue
        statuses.append(node.get("status", "unavailable"))
        value = node.get(field)
        if finite(value) and value >= 0 and node.get("status") in ("measured", "partial"):
            values.append(value)
    return {
        "status": (
            "measured"
            if values and all(s == "measured" for s in statuses)
            else "partial"
            if values
            else "unavailable"
        ),
        "value": max(values) if values else None,
    }


def resources(records: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "scope": "observed_peaks_in_recorded_lifecycles",
        "limitations": ["Sampling can miss short peaks; these are not independent cold peaks."],
        "variants": {},
    }
    for side in ("baseline", "candidate"):
        rows = [r for r in records if r.get("variant") == side]
        if not rows:
            continue
        memory: dict[str, Any] = {}
        for phase in ("setup", "inference"):
            measured = (
                rows
                if phase == "setup"
                else [r for r in rows if r.get("stage") in ("latency", "quality")]
            )
            memory[phase] = {
                "process_peak_mib": maximum(
                    measured, ("memory", "sampler", phase), "sampled_gpu_peak_mib"
                ),
                **{
                    field: maximum(measured, ("memory", "torch_" + phase, field), "value")
                    for field in ("allocated_bytes", "reserved_bytes")
                },
            }
        size = {
            field: maximum(
                rows, ("size", field), "value" if field.startswith("unique") else "total_bytes"
            )
            for field in (
                "unique_parameter_buffer_storage_bytes",
                "checkpoint_files_bytes",
                "export_files_bytes",
            )
        }
        preparation = {
            field: maximum(rows, ("preparation", field), "value")
            for field in ("setup_seconds", "backend_preparation_seconds", "warmup_seconds")
        }
        result["variants"][side] = {
            "memory": memory,
            "size_bytes": size,
            "maximum_stage_seconds": preparation,
            "original_encoder_retained": next(
                (
                    r["size"]["original_encoder_retained"]
                    for r in rows
                    if "original_encoder_retained" in r.get("size", {})
                ),
                None,
            ),
        }
    return result


def rules_view(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in records:
        key = tuple(row.get(k) for k in ("variant", "bucket", "batch_size"))
        proof = pick(row, "requested applied already_active skipped")
        choices = groups.setdefault(key, [])
        if proof not in choices:
            choices.append(proof)
    return [
        {
            "variant": key[0],
            "bucket": key[1],
            "batch_size": key[2],
            "status": "consistent" if len(proofs) == 1 else "divergent",
            **(
                proofs[0]
                if len(proofs) == 1
                else {
                    "warning": "Rule evidence differs between stages; common application unknown.",
                    "observations": proofs,
                }
            ),
        }
        for key, proofs in groups.items()
    ]


def report_view(
    report: dict[str, Any],
    *,
    artifacts: dict[str, Any] | None = None,
    identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Never mutate the full report or revise its acceptance decisions."""
    baseline_only = report.get("baseline_only") is True or report.get("mode") == "baseline"
    evidence = report.get("baseline", report) if baseline_only else report.get("candidate", report)
    result = {
        "view_version": 1,
        **pick(
            report,
            "status complete comparison_design baseline_reused onnx "
            "speed_status verdict_status memory_status quality_evaluated error_type "
            "result_version acceptance_version coverage excluded_cells baseline_only",
        ),
        **pick(
            evidence,
            "mode comparison all_cells_faster all_cells_meet_threshold "
            "independently_confirmed between_session_drift_checked monitoring_status "
            "preparation_status size_status profile_status errors "
            "all_available_cells_faster all_available_cells_meet_threshold "
            "result_version acceptance_version coverage excluded_cells",
        ),
    }
    result["identity"] = identity or {"status": "unavailable"}
    result.update(
        pick(
            report,
            "all_cells_faster all_cells_meet_threshold "
            "all_available_cells_faster all_available_cells_meet_threshold",
        )
    )
    if baseline_only:
        result["baseline_only"] = True
        for field in (
            "all_cells_faster",
            "all_cells_meet_threshold",
            "all_available_cells_faster",
            "all_available_cells_meet_threshold",
            "verdict_status",
        ):
            result.pop(field, None)
    result["stages"] = [pick(stage, "name status") for stage in report.get("stages", [])]
    env = evidence.get("environment") or {}
    result["environment"] = pick(
        env,
        "gpu gpu_name vram_bytes gpu_total_memory gpu_memory_mib "
        "driver cuda python monitor_method torch_cuda torch_version "
        "device_name gpu_model",
    )
    result["runtime_versions"] = pick(
        env.get("packages"), "torch transformers onnxruntime onnxruntime-gpu gliner2 laya"
    )
    result["reference_compatibility"] = pick(
        evidence.get("reference_compatibility"),
        "status reference_result_version lifecycle_differs source_inventory_differs "
        "baseline_repeated warnings",
    )
    reference = result["reference_compatibility"]
    if reference.get("lifecycle_differs") and not reference.get("warnings"):
        reference["warnings"] = [
            "Reference process lifecycle differs. Timing and memory include that difference."
        ]
    result["precision"] = deepcopy(evidence.get("precision", {"status": "unavailable"}))
    result["cells"] = {}
    if "coverage" in result and not baseline_only:
        result["passed_cells"] = sum(
            cell.get("status") in ("passed", "reference_pass", "confirm_pass")
            for cell in report.get("cells", {}).values()
        )
    workers = evidence.get("worker_evidence", [])
    for key, cell in report.get("cells", {}).items():
        item = pick(
            cell,
            "bucket batch_size complete status optimization_status speed_status faster timing_unit "
            "throughput p50 p95 p95_reduction reasons comparison_design uncertainty_note "
            "baseline_series_p50_ms candidate_series_p50_ms baseline_series_p95_ms "
            "candidate_series_p95_ms baseline_drift_p95 candidate_drift_p95 aa_envelope_p95 "
            "between_session_drift_checked verdict_status memory_status errors",
        )
        item.update(pick(cell, "oom_variants failures origin"))
        if baseline_only:
            item.pop("faster", None)
            item.pop("verdict_status", None)
        ratio = cell.get("p95", {}).get("ratio")
        speedup = 1 / ratio if finite(ratio) and ratio > 0 else None
        if not baseline_only:
            item["p95_speedup"] = speedup if finite(speedup) else None
        if "verdicts" in cell and not baseline_only:
            item["verdicts"] = agreement(cell["verdicts"])
        matching = [
            w
            for w in workers
            if w.get("bucket") == cell.get("bucket")
            and w.get("batch_size") == cell.get("batch_size")
        ]
        item["resources"] = resources(matching + cell.get("series_evidence", []))
        result["cells"][key] = item
    result["rules"] = rules_view(report.get("rule_evidence", []))
    quality = report.get("quality", evidence.get("quality", {}))
    result["quality"] = quality_view(quality.get("quality", quality))
    result["single_to_batch"] = {
        key: {side: agreement(v) for side, v in sides.items()}
        for key, sides in evidence.get("single_to_batch", {}).items()
    }
    result["quantization"] = pick(
        evidence.get("quantization"), "status quality_preserved acceptance"
    )
    result["quantization"]["by_batch_size"] = {
        size: {
            **pick(
                cell,
                "status required_buckets measured_buckets macro_changed_fraction "
                "macro_unstable_fraction",
            ),
            "buckets": {bucket: agreement(v) for bucket, v in cell.get("buckets", {}).items()},
        }
        for size, cell in evidence.get("quantization", {}).get("by_batch_size", {}).items()
    }
    result["artifacts"] = artifacts or {}
    return json_numbers(result)


def report_summary(view: dict[str, Any]) -> dict[str, Any]:
    """Keep the default CLI focused on outcomes; full evidence stays in --debug."""
    result = {
        "view_version": 2,
        **pick(
            view,
            "status complete comparison_design quality_evaluated error_type errors onnx "
            "result_version acceptance_version coverage excluded_cells baseline_only passed_cells "
            "all_cells_faster all_cells_meet_threshold "
            "all_available_cells_faster all_available_cells_meet_threshold",
        ),
        "model": view.get("identity", {})
        .get("variants", {})
        .get("baseline", {})
        .get("weights", {})
        .get("repo"),
        "gpu": view.get("environment", {}).get("gpu"),
        "latency_unit": "milliseconds_per_batch",
        "cells": {},
    }
    for key, cell in view.get("cells", {}).items():
        item = pick(
            cell,
            "status complete optimization_status speed_status verdict_status p95_speedup "
            "reasons errors oom_variants failures origin",
        )
        for quantile in ("p50", "p95"):
            for side in ("baseline", "candidate"):
                if view.get("baseline_only") and side == "candidate":
                    continue
                item[f"{side}_{quantile}_ms"] = cell.get(quantile, {}).get(f"{side}_ms")
            if view.get("result_version") == 6 and "ratio_interval_95" in cell.get(quantile, {}):
                item[f"{quantile}_ratio_interval_95"] = deepcopy(
                    cell[quantile]["ratio_interval_95"]
                )
        item["verdicts"] = pick(
            cell.get("verdicts"),
            "status n changed_count unstable_count within_tolerance verdict_status",
        )
        if "onnx" in view:
            item["resources"] = deepcopy(cell.get("resources", {}))
        if view.get("baseline_only"):
            item.pop("verdicts", None)
            item.pop("verdict_status", None)
            item["resources"] = deepcopy(cell.get("resources", {}))
        if view.get("result_version") == 6 and not view.get("baseline_only"):
            item["verdicts"].update(
                pick(cell.get("verdicts"), "changed_fraction changed_fraction_ci95")
            )
        if view.get("result_version") == 6 and "p95_reduction" in cell:
            item["p95_reduction"] = deepcopy(cell["p95_reduction"])
        result["cells"][key] = item
    result["warnings"] = deepcopy(view.get("reference_compatibility", {}).get("warnings", []))
    if view.get("quality"):
        result["quality"] = deepcopy(view["quality"])
    result["details"] = {
        **pick(view.get("artifacts"), "report.json"),
        "command": "Use report <run> --debug for intervals, noise, memory and execution evidence.",
    }
    return result


def json_numbers(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: json_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_numbers(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value
