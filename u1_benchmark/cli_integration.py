"""One CLI evaluation delegates every measurement to the existing U1 runner."""

import json
import time
from copy import deepcopy
from pathlib import Path

from . import cli_events
from .core import digest, sha, write
from .process import check_archive_target, finish_archive
from .v4_privacy import clean_metadata, public_config


def _graph_identity(graph):
    if graph is None:
        return None
    return graph["inventory_sha256"], graph["target"]


def _read_object(path):
    from .v4_report import read

    value = read(path)
    if not isinstance(value, dict):
        raise ValueError("Expected an evaluation JSON object")
    return value


def read_snapshot(path):
    document = _read_object(path)
    # Legacy plans can omit these fields, but present values must be objects.
    config = document.get("config", {})
    if not isinstance(config, dict):
        raise ValueError("Invalid evaluation config")
    if not isinstance(document.get("variant_identities", {}), dict):
        raise ValueError("Requested variant identities must be an object")
    for key in ("data", "quality_data", "baseline", "candidate"):
        if not isinstance(config.get(key, {}), dict):
            raise ValueError(f"Invalid evaluation config: {key}")
    for side in ("baseline", "candidate"):
        if not isinstance(config.get(side, {}).get("execution", {}), dict):
            raise ValueError(f"Invalid execution config: {side}")
    return document


def check_replayed_status(report, name):
    if "terminal_status_mismatch" in report.get("errors", ()):
        raise ValueError(f"Stage status differs from verified result for {name}")


def _linked_plan(requested, state):
    return (
        "stage_linkage_version" in requested
        or (requested.get("plan_version") == 2 and "variant_identities" in requested)
        or "external_baseline_ref" in state
        or any("resolved_sha256" in record for record in state.get("stages", []))
    )


def _validate_stage_linkage(root, state, requested, reports):
    """Join frozen launch identities, not merely individually valid reports."""
    from .v4_report import archive_failed, safe

    stages = {}
    records = {item["name"]: item for item in state["stages"]}
    if len(records) != len(state["stages"]) or records.keys() - {
        "baseline",
        "candidate",
        "quality",
    }:
        raise ValueError("Duplicate or unknown evaluation stage")
    linked_run = _linked_plan(requested, state)
    expected_ids = requested.get("variant_identities", {})
    config = requested.get("config", {})
    baseline_only = bool(state.get("baseline_only"))
    if state["status"] == "completed":
        if linked_run and not isinstance(requested.get("config"), dict):
            raise ValueError("Missing frozen evaluation config")
        if "config" in requested:
            baseline_only = "candidate" not in config
            if bool(state.get("baseline_only")) != baseline_only:
                raise ValueError("Requested baseline-only flag differs from evaluation")
            variants = {side for side in ("baseline", "candidate") if side in config}
            check_ids = "variant_identities" in requested or (
                linked_run and requested.get("plan_version") == 2
            )
            if "baseline" not in variants or (
                check_ids and (not isinstance(expected_ids, dict) or set(expected_ids) != variants)
            ):
                raise ValueError("Requested variant identities differ from config")
        external = state.get("external_baseline_ref") is True
        if baseline_only and external:
            raise ValueError("Baseline-only evaluation cannot use an external baseline reference")
        if baseline_only and state.get("baseline_reused"):
            raise ValueError("Baseline-only evaluation cannot reuse a baseline reference")
        if not baseline_only and reports.get("candidate", {}).get("complete"):
            # Before stage linkage, the ledger could be absent. A local baseline
            # must still agree with both the reuse flag and the measurement files.
            reused = state["baseline_reused"]
            expected_reuse = external if linked_run else "baseline" not in reports
            if reused is not expected_reuse or (reused and "baseline" in records):
                raise ValueError("Baseline reuse differs from evaluation evidence")
        if archive_failed(state, safe(root, "archive_status.json")):
            raise ValueError("Failed outer archive in completed evaluation")
        for name in records.keys() | reports.keys():
            path = safe(root, f"{name}/status.json")
            stage_state = _read_object(path) if path.is_file() else {}
            receipt = safe(root, f"{name}/archive_status.json")
            if archive_failed(records.get(name, {})) or archive_failed(stage_state, receipt):
                raise ValueError(f"Failed stage archive in completed evaluation: {name}")
    if linked_run and state["status"] == "completed":
        expected = [] if external else ["baseline"]
        if not baseline_only:
            expected.append("candidate")
        if config.get("quality_data") or (
            "quality" in records and not safe(root, "quality/resolved_run.json").is_file()
        ):
            # A lost native snapshot stays incomplete, never a CLI quality add-on.
            expected.append("quality")
        for name in expected:
            if name not in records:
                raise ValueError(f"Missing resolved stage digest for {name}")
        if list(records) != expected:
            raise ValueError("Unexpected evaluation stages or order")
    for name, mode in (("baseline", "baseline"), ("candidate", "search"), ("quality", "quality")):
        if name not in reports:
            continue
        path = safe(root, f"{name}/resolved_run.json")
        linked = records.get(name, {}).get("resolved_sha256")
        if not path.is_file():
            if linked:
                raise ValueError(f"Missing linked stage identity for {name}")
            continue  # A short-circuited worker has no frozen evidence yet.
        if linked_run and not linked:
            raise ValueError(f"Missing resolved stage digest for {name}")
        resolved = read_snapshot(path)
        if "config" not in resolved and not reports[name].get("complete"):
            continue
        cfg = resolved.get("config", {})
        if cfg.get("mode") != mode or cfg.get("pilot") is not False:
            raise ValueError(f"Stage role differs for {name}")
        if linked is not None and sha(path) != linked:
            raise ValueError(f"Resolved stage identity differs for {name}")
        sides = ("baseline",) if name == "baseline" else ("baseline", "candidate")
        if baseline_only:
            sides = ("baseline",)
        for side in ("baseline", "candidate"):
            if bool(side in cfg) != bool(side in sides):
                raise ValueError(f"Stage variant differs for {name}")
            if side in cfg and config and cfg[side] != config.get(side):
                raise ValueError(f"Requested model differs for {name}/{side}")
            identity = resolved.get("variant_identities", {}).get(side)
            if identity is None and "variant_identities" not in resolved and side in cfg:
                identity = digest(cfg[side])
            if side in cfg and expected_ids and identity != expected_ids.get(side):
                raise ValueError(f"Requested variant identity differs for {name}/{side}")
        if config:
            keys = (
                ("quality_batch_sizes", "label_mapping", "seed", "comparison")
                if name == "quality"
                else ("buckets", "batch_sizes_by_bucket", "seed", "comparison")
            )
            for key in keys:
                if cfg.get(key) != config.get(key):
                    raise ValueError(f"Requested {key} differs for {name}")
            source = "quality_data" if name == "quality" else "data"
            if cfg.get(source, {}).get("manifest_sha256") != config.get(source, {}).get(
                "manifest_sha256"
            ):
                raise ValueError(f"Requested manifest differs for {name}")
        stages[name] = resolved
    # Validate only after stage finalization. A native runner builds its first
    # summary while its own status still says "completed".
    if state["status"] == "completed":
        for name, record in records.items():
            if name not in stages:
                # No native snapshot: e.g. separate --quality output cannot stand in
                # for a lost native quality stage. Keep the incomplete report.
                continue
            status = _read_object(safe(root, f"{name}/status.json")).get("status")
            # Old stage files may keep the transport marker instead of the derived status.
            if status == "completed":
                status = reports[name]["status"]
            if record["status"] not in ("completed", status):
                raise ValueError(f"Contradictory stage status for {name}")
    identities = {}
    models = {}
    for name, resolved in stages.items():
        for side in ("baseline", "candidate"):
            if side not in resolved["config"]:
                continue
            model = resolved["config"][side]
            identity = resolved.get("variant_identities", {}).get(side)
            if side in models and model != models[side]:
                raise ValueError(f"Stage models differ for {name}/{side}")
            if identity is not None and side in identities and identities[side] != identity:
                raise ValueError(f"Stage variant identities differ for {name}/{side}")
            models[side] = model
            if identity is not None:
                identities[side] = identity
    # External references have no measured local baseline to bind. Their native
    # report still authenticates the complete embedded reference snapshot.
    if (
        "candidate" in stages
        and "baseline" not in stages
        and (
            state.get("external_baseline_ref") is False
            or (
                linked_run
                and state["status"] == "completed"
                and state.get("external_baseline_ref") is not True
            )
            or "baseline" in reports
        )
    ):
        raise ValueError("Missing measured local baseline")
    if "baseline" in stages and "candidate" in stages:
        reference_path = safe(root, "candidate/reference.json")
        if not reference_path.is_file():
            if not reports["candidate"].get("complete"):
                return  # Resolution may fail before the reference is frozen.
            raise ValueError("Missing candidate reference identity")
        files = _read_object(reference_path).get("files")
        if not isinstance(files, dict):
            raise ValueError("Invalid candidate reference files")
        for name, expected in files.items():
            path = safe(root / "baseline", name)
            if not path.is_file() or sha(path) != expected:
                raise ValueError("Candidate reference differs from local baseline")
        if files.get("resolved_run.json") != sha(safe(root, "baseline/resolved_run.json")):
            raise ValueError("Candidate reference lacks local baseline identity")


def report(directory, *, save=True):
    from .v4_report import build, onnx_summary, withdraw_speed_approval

    root = Path(directory)
    state = _read_object(root / "status.json")
    if state.get("status") not in ("completed", "running", "failed", "timeout", "interrupted"):
        raise ValueError("Unknown evaluation status")
    if not isinstance(state.get("stages", []), list) or any(
        not isinstance(stage, dict) or not isinstance(stage.get("name"), str)
        for stage in state.get("stages", [])
    ):
        raise ValueError("Invalid evaluation stage ledger")
    requested = root / "requested_plan.json"
    requested_document = read_snapshot(requested) if requested.is_file() else {}
    if "stages" not in state:
        if _linked_plan(requested_document, state):
            raise ValueError("Missing evaluation stage ledger")
        state["stages"] = []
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
    native_quality = (root / "quality/resolved_run.json").is_file() or any(
        stage["name"] == "quality" for stage in state["stages"]
    )
    stopped = state["status"] in ("running", "failed", "timeout", "interrupted")
    recorded = {stage["name"] for stage in state["stages"]}
    require_recorded = stopped and _linked_plan(requested_document, state)
    if requested.is_file():
        config = requested_document.get("config", {})
        native_quality |= bool(config.get("quality_data"))
        graph = onnx_summary(config)
        if graph:
            result["onnx"] = graph
    for name in ("baseline", "candidate", "quality"):
        target = root / name
        if name == "baseline" and state.get("external_baseline_ref") is True:
            continue
        if name == "quality" and not native_quality and requested.is_file():
            continue
        if require_recorded and name not in recorded:
            # The runner has not returned, so no frozen identity was registered.
            # Preserve only the early-failure display, never its job evidence.
            if not (target / "resolved_run.json").exists() and (target / "status.json").is_file():
                status = _read_object(target / "status.json").get("status")
                if status in ("failed", "timeout", "interrupted"):
                    result[name] = {
                        "status": status,
                        "complete": False,
                        "environment": None,
                        "cells": {},
                        "verdict_status": "not_measured",
                        "speed_status": "not_measured",
                        "memory_status": "unavailable",
                    }
            continue
        if (target / "status.json").is_file():
            result[name] = build(target, save=False)
            check_replayed_status(result[name], name)
    candidate = result.get("candidate", {})
    # The stages are independently replayable. Never join two valid reports
    # just because they were placed under the same directory.
    identity = _graph_identity(result.get("onnx"))
    known = requested.is_file()
    for name in ("candidate", "quality"):
        stage = result.get(name, {})
        quality = stage.get("quality", {})
        if not (
            stage.get("complete")
            or stage.get("onnx")
            or stage.get("cells")
            or quality.get("quality_evaluated")
            or quality.get("quality_by_batch_size")
        ):
            continue
        observed = _graph_identity(stage.get("onnx"))
        if known and observed != identity:
            raise ValueError(f"ONNX identity differs for {name}")
        identity, known = observed, True
    _validate_stage_linkage(
        root,
        state,
        requested_document,
        {name: result[name] for name in ("baseline", "candidate", "quality") if name in result},
    )
    if candidate:
        if candidate.get("onnx"):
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
    result["rule_evidence"] = [
        record
        for name in ("baseline", "candidate", "quality")
        for record in result.get(name, {}).get("rule_evidence", [])
    ]
    quality = result.get("quality", {}).get("quality", {})
    if (native_quality or "quality" in result) and not result.get("quality", {}).get("complete"):
        result.update(complete=False)
        if result.get("result_version") != 6 or result["status"] not in ("rejected", "partial_oom"):
            result["status"] = "incomplete"
    result["quality_evaluated"] = quality.get("quality_evaluated", False)
    if quality.get("quality_by_batch_size") and not result.get("baseline_only"):
        result["team_quality"] = team_quality(root / "quality", quality)
    required_speed = "baseline" if state.get("baseline_only") else "candidate"
    if not stopped and required_speed not in result:
        result.update(status="incomplete", complete=False)
    if stopped:
        result.update(status=state["status"], complete=False, error_type=state.get("error_type"))
        if candidate:
            # Keep the independently verified stage intact in the nested report.
            result["cells"] = deepcopy(candidate["cells"])
            withdraw_speed_approval(result)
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

    resolved = _read_object(directory / "resolved_run.json")
    mapping = resolved["config"]["label_mapping"]
    if set(mapping["labels"]) != {"safe", "unsafe"}:
        return {"status": "not_applicable", "reason": "explicit_safe_unsafe_mapping_required"}
    # The native report already checked membership and order against the
    # frozen plans. Join legacy rows in their public (hashed) ID space.
    public_rows = resolved["quality_rows"]
    hashed = all("id_sha256" in row and "id" not in row for row in public_rows)
    id_key = "id_sha256" if hashed else "id"
    rows = [
        QualityRow(r[id_key], "", mapping["targets"][r["target"]], r.get("slices", {}))
        for r in public_rows
    ]
    # A worker may have passed even though offline validation rejected its
    # inputs or placement. Only use pairs accepted by the native report.
    cells = summary["quality_by_batch_size"]
    results = {size: {"status": "unavailable"} for size in cells}
    pairs = {}
    for path in sorted((directory / "jobs").glob("*/job.json")):
        job = _read_object(path)
        if job["stage"] != "quality":
            continue
        size = str(job["quality_batch_size"])
        cell = cells.get(size, {})
        comparison = cell.get("baseline_to_candidate", {})
        if comparison.get("status") not in ("complete", "partial"):
            continue
        pairs.setdefault(size, {}).setdefault(job["variant"], []).append(path.parent)

    def convert(folder):
        predictions = [
            json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()
        ]
        converted = []
        for item in predictions:
            passed = item["status"] == "passed"
            converted.append(
                Prediction(
                    digest(item["id"]) if hashed else item["id"],
                    "ok"
                    if passed
                    else "over_limit"
                    if item["status"] == "over_limit"
                    else "inference_error",
                    mapping["verdicts"][item["score"]["label"]] if passed else None,
                )
            )
        return converted

    for size, sides in pairs.items():
        if set(sides) != {"baseline", "candidate"}:
            continue
        # Rejected repeats are absent from the verified summary. Never
        # substitute a result by taking the last file from the directory.
        variants = cells[size].get("variants", {})
        if any(
            len(paths) != len(variants.get(side, {}).get("repeats", [None]))
            or any(_read_object(p / "result.json").get("status") != "passed" for p in paths)
            for side, paths in sides.items()
        ):
            continue
        results[size] = compare_predictions(
            rows,
            convert(sides["baseline"][-1]),
            convert(sides["candidate"][-1]),
            legacy_f1=resolved.get("acceptance_version", 1) == 1,
        )
    evaluated = any(item.get("status") != "unavailable" for item in results.values())
    return {
        "status": "evaluated" if evaluated else "unavailable",
        "by_batch_size": results,
        "quality_preserved": None,
    }


def _launch_document(document, private):
    """Keep a movable launch plan without changing the measured worker snapshot."""
    if "_launch_profile" not in document:
        return document
    saved = deepcopy(document)
    profile = saved.pop("_launch_profile")
    config = saved["config"]
    lock = config["environment_lock"]
    target = private / "environment.lock.json"
    with target.open("xb") as stream:
        stream.write(Path(lock["path"]).read_bytes())
    if sha(target) != lock["sha256"]:
        raise ValueError("Resolved environment lock changed before evaluation")
    config["environment"] = {"profile": profile}
    lock["path"] = "./environment.lock.json"
    saved["environment_lock_relative_to"] = "plan"
    return saved


def evaluate(document, output, baseline_ref=None, *, runner=None):
    from .v4_config import validate_config
    from .v4_evidence import immutable
    from .v4_runner import run

    if document["config"].get("pilot", False) is not False:
        raise ValueError("gt eval requires a full run; use tools/benchmark.py run --pilot")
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
    cfg.setdefault("pilot", False)
    public = public_config(cfg)
    root.mkdir(parents=True, exist_ok=False)
    # Retain the exact launch contract even if the outer worker is killed mid-run.
    private = root / ".private"
    private.mkdir(mode=0o700)
    document = _launch_document(document, private)
    write(private / "evaluated_plan.json", document)
    external_reference = baseline_ref is not None
    state = {
        "status": "running",
        "baseline_reused": False,
        "stages": [],
        "requested_config_sha256": digest(cfg),
        "external_baseline_ref": external_reference,
    }
    if baseline_only:
        state["baseline_only"] = True
    write(root / "status.json", state)
    # The local plan is executable and may contain user annotations and secrets.
    # Archive the measurement config, not arbitrary caller-supplied plan metadata.
    immutable(
        root / "requested_plan.json",
        {
            "plan_version": 2,
            "stage_linkage_version": 1,
            "config": public,
            "variant_identities": {
                side: digest(cfg[side]) for side in ("baseline", "candidate") if side in cfg
            },
        },
    )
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
        resolved_path = root / name / "resolved_run.json"
        if resolved_path.is_file():
            record["resolved_sha256"] = sha(resolved_path)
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
            if state["status"] not in ("failed", "timeout", "interrupted"):
                state.update(status="failed", error_type=type(error).__name__)
                write(root / "status.json", state)
            result = {**state, "report_error_type": type(error).__name__, "complete": False}
            write(root / "report.json", result)
        evaluation = {
            "verdict_status": result.get("verdict_status", "incomplete"),
            "status": result["status"],
        }
        if result.get("result_version") == 6 and "acceptance_version" in result:
            evaluation.update(result_version=6, acceptance_version=result["acceptance_version"])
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
    from .v4_config import resolve_local_spec, verify_local_sources
    from .v4_evidence import check_requested_lock, configure_gpu
    from .v4_worker import responses, safe_metadata

    adapter = None
    proven_shapes = set()

    def projected_metadata():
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

    def metadata():
        projected = projected_metadata()
        return clean_metadata(projected, local_paths) if local_paths else projected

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
                private = set()
                variant = resolve_local_spec(config["variant"], Path.cwd(), private_paths=private)
                local_paths = sorted(private, key=len, reverse=True)
                verify_local_sources(variant)
                configure_gpu(config["environment"])
                bounded_ort = (
                    variant.get("adapter") in ("gliner", "hf_sequence_classification")
                    and variant.get("execution", {}).get("runtime") == "ort"
                )
                adapter = load_adapter(variant, directory)
                if variant != config["variant"] and adapter.metadata.get(
                    "variant_sha256"
                ) == digest(variant):
                    adapter.metadata["variant_sha256"] = digest(config["variant"])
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
