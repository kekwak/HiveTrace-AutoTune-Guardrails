"""Baseline once, independent reference comparison, optional paired confirmation."""
from copy import deepcopy
from pathlib import Path
import shutil
import time
import uuid

from .core import ROOT, digest, read, sha, write
from .process import check_archive_target, finish_archive, invoke
from .v4_config import (ACCEPTANCE_VERSION, ONNX_PLACEMENT_FORMAT, PROTOCOL_VERSION,
                        RESULT_VERSION, local_path_fields, resolve_local_spec, validate_config)
from .v4_data import DataError, load_speed, verified
from .v4_evidence import check_reference, check_requested_lock, copy_reference, immutable, read_reference, source_inventory, source_path, ReferenceMismatch
from .v4_planning import cells, execution_plan, group_identity
from .v4_privacy import TENSOR_ROLE_ENCODING, public_config, public_monitoring


def input_indices(data):
    from .v4_worker import public_index
    return {b: [{"id": r["id"], **public_index(r["index"])} for r in rows] for b, rows in data.items()}


def inputs(cfg):
    if cfg["mode"] == "quality":
        source = cfg["quality_data"]
        rows, manifest = verified(source["path"], source["manifest_sha256"])
        if manifest["kind"] != "quality":
            raise ValueError("Expected labeled quality data")
        from .quality import validate_mapping
        validate_mapping(rows, cfg["label_mapping"])
        return rows, manifest, {}
    source = cfg["data"]
    data, manifest = load_speed(source["path"], cfg["baseline"], cfg["buckets"], cfg["mode"],
                                cfg["pilot"], source["manifest_sha256"])
    if any(size > len(data[bucket]) for bucket, size in cells(cfg)):
        raise DataError("Requested batch exceeds unique prepared input count")
    return data, manifest, input_indices(data)


def plan(config, *, resume_baseline=None, resume_sha256=None):
    cfg = validate_config(config)
    from .capabilities import variants
    capabilities = variants(cfg)
    if cfg.get("environment_lock"):
        try:
            check_requested_lock(cfg)
        except (ValueError, OSError, KeyError) as error:
            return {"status": "not_ready", "phase": "environment", "error_type": type(error).__name__,
                    "diagnostic_code": "environment_lock_mismatch", "gpu_checked": False}
    try:
        data, manifest, indices = inputs(cfg)
    except (DataError, OSError) as error:
        return {"status": "not_ready", "phase": "data", "error_type": type(error).__name__,
                "schema_version": 4, "data_ready": False, "gpu_checked": False, "capabilities": capabilities}
    sources = source_inventory()
    resume = None
    try:
        if resume_baseline is not None:
            from .v4_resume import prepare
            resume, _, _ = prepare(resume_baseline, cfg, sources, indices, manifest, expected_sha256=resume_sha256)
        reference = read_reference(cfg["baseline_ref"]) if cfg["mode"] == "search" else None
        if reference:
            check_reference(cfg, reference, sources, indices)
    except (ValueError, OSError) as error:
        return {"status": "not_ready", "phase": "reference", "error_type": type(error).__name__,
                "diagnostic_code": error.code if isinstance(error, ReferenceMismatch) else "reference_invalid",
                "schema_version": 4, "data_ready": True, "reference_ready": False, "gpu_checked": False}
    excluded = reference["excluded_cells"] if reference else []
    jobs, groups = execution_plan(cfg, data, reference["resolved"]["schedule"] if reference else None,
                                  excluded=excluded)
    variants = ["candidate"] if cfg["mode"] == "search" else ["baseline"] + (["candidate"] if "candidate" in cfg else [])
    grid = [] if cfg["mode"] == "quality" else [(b, s) for b, s in cells(cfg) if f"{b}/{s}" not in excluded]
    if resume:
        count = len(resume["reused_cells"])
        grid, groups = grid[count:], groups[count:]
        jobs = [job for job in jobs if (job["bucket"], job["batch_size"]) in grid]
    result = {"status": "ready", "schema_version": 4, "mode": cfg["mode"], "pilot": cfg["pilot"],
              "effective_settings": cfg, "capabilities": capabilities, "data_ready": True, "reference_ready": bool(reference),
              "excluded_cells": excluded, "acceptance_version": ACCEPTANCE_VERSION,
              "quality_workers": len(variants) if cfg["mode"] == "quality" else 0,
              "preflight_stages": len(grid) * len(variants), "latency_stages": len(jobs),
              "preflight_workers": sum(all(s["stage"] == "preflight" for s in g["stages"]) for g in groups),
              "latency_workers": sum(any(s["stage"] == "latency" for s in g["stages"]) for g in groups),
              "model_loads": len(groups), "model_worker_processes": len(groups),
              "warmup_batches": 20 * len(jobs), "timed_batches": sum(len(j["batches"]) for j in jobs),
              "timed_input_occurrences": sum(len(j["ids"]) for j in jobs),
              "memory_workers": 0, "profile_workers": len(grid) * len(variants) if cfg["profile_trace"] else 0,
              "environment_verified": False, "gpu_checked": False}
    if resume:
        result["resume"] = {k: v for k, v in resume.items() if k != "files"}
    if reference:
        result["reference_compatibility"] = check_reference(cfg, reference, sources, indices)
    if cfg["mode"] == "quality":
        result["quality_input_occurrences"] = len(data) * len(variants) * len(cfg["quality_batch_sizes"])
    return result


def run(config, output_dir, *, preflight_only=False, launcher=invoke, progress=None,
        resume_baseline=None, resume_sha256=None):
    from . import cli_events
    cfg = validate_config(config)
    source_root = Path.cwd()
    relative_sources = any(isinstance(value[key], str) and not Path(value[key]).expanduser().is_absolute()
                           for side in ("baseline", "candidate") if side in cfg
                           for value, key in local_path_fields(cfg[side]))
    if preflight_only:
        cfg["mode"] = "smoke"
        cfg.pop("baseline_ref", None)
    directory = Path(output_dir).resolve()
    check_archive_target(directory)
    directory.mkdir(parents=True, exist_ok=False)
    private = directory / ".private"
    private.mkdir(mode=0o700)
    start = time.monotonic()
    deadline = start + cfg["timeout_seconds"]
    state = {"status": "running", "schema_version": 4, "quality_evaluated": False, "stages": []}
    write(directory / "status.json", state)

    def launch_command(args, log):
        launcher(args, log, deadline - time.monotonic())

    try:
        cli_events.stage("environment")
        check_requested_lock(cfg)
        data, manifest, indices = inputs(cfg)
        sources = source_inventory()
        resume = None
        skip = 0
        if resume_baseline is not None:
            from .v4_resume import prepare
            resume, previous_stages, previous_env = prepare(resume_baseline, cfg, sources, indices, manifest,
                                                            directory, expected_sha256=resume_sha256)
            skip = len(resume["reused_cells"])
        reference = read_reference(cfg["baseline_ref"]) if cfg["mode"] == "search" else None
        if reference:
            cli_events.stage("reference")
            check_reference(cfg, reference, sources, indices)
        python = Path(cfg["environment"]) / "venv/bin/python"
        if not python.is_file():
            raise FileNotFoundError("Pinned environment Python missing")
        launch_command([python, ROOT / "tools/benchmark.py", "_runtime_v4", "--environment", cfg["environment"],
                        "--output", private / "runtime.json"], private / "runtime.log")
        environment = read(private / "runtime.json")
        from .v4_evidence import environment_identity
        if resume:
            if environment_identity(previous_env) != environment_identity(environment):
                raise ReferenceMismatch("reference_environment_differs")
            state["stages"] = previous_stages
            state["resume"] = {k: v for k, v in resume.items() if k != "files"}
        if reference:
            compatibility = check_reference(cfg, reference, sources, indices, environment)
            state["reference_compatibility"] = compatibility
            copy_reference(reference, directory)
        excluded = reference["excluded_cells"] if reference else []
        jobs, groups = execution_plan(cfg, data, reference["resolved"]["schedule"] if reference else None,
                                      excluded=excluded)
        if progress is not None:
            latency = sum(s["stage"] == "latency" for g in groups[skip:] for s in g["stages"])
            progress({"mode": cfg["mode"], "model_loads": len(groups) - skip,
                      "latency_stages": latency, "warmup_batches": 20 * latency, "resume": state.get("resume"),
                      "reference_compatibility": state.get("reference_compatibility")})
        private_config = private / "config.json"
        private_config_sha = immutable(private_config, cfg)
        local_sources = ({"local_sources_sha256": immutable(private / "local_sources.json", {"root": str(source_root)})}
                         if relative_sources else {})
        resolved = {"schema_version": 4, "result_version": RESULT_VERSION, "protocol_version": PROTOCOL_VERSION,
                    "acceptance_version": ACCEPTANCE_VERSION, "excluded_cells": excluded,
                    "tensor_role_encoding": TENSOR_ROLE_ENCODING,
                    "config": public_config(cfg), "config_sha256": digest(cfg),
                    "variant_identities": {k: digest(cfg[k]) for k in ("baseline", "candidate") if k in cfg},
                    "source_inventory": sources, "environment": environment,
                    "session_id": str(uuid.uuid4()), "created_at": time.time(), "input_indices": indices,
                    "data_manifest_sha256": digest(manifest), "schedule": jobs,
                    "monitoring_validation": None, "execution_groups": [group_identity(g) for g in groups]}
        from .v4_lifecycle import CACHE_POLICY
        from .capabilities import variants
        resolved['capabilities'] = variants(cfg)
        resolved["cache_policy"] = CACHE_POLICY
        if "onnx_artifact" in cfg.get("candidate", {}).get("execution", {}):
            resolved["onnx_placement_format"] = ONNX_PLACEMENT_FORMAT
        if cfg["profile_trace"]:
            resolved["profile_trace_integrity"] = "sha256"
        if resume:
            resolved["resume"] = resume
        if reference:
            resolved["reference_manifest_sha256"] = sha(directory / "reference.json")
            resolved["reference_compatibility"] = check_reference(cfg, reference, sources, indices, environment)
        if cfg["mode"] == "quality":
            resolved["quality_protocol_version"] = 2
            fields = ("id", "target", "target_role", "target_index", "slices", "content_sha256", "text_sha256")
            resolved["quality_rows"] = [{k: row[k] for k in fields if k in row} for row in data]
        if cfg.get("monitor_validation"):
            check = read(cfg["monitor_validation"])
            resolved["monitoring_validation"] = public_monitoring(check, environment_identity(environment))
        state["resolved_sha256"] = immutable(directory / "resolved_run.json", resolved)
        write(directory / "status.json", state)
        for name in sources:
            target = directory / "sources" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_path(name), target)
        for name in ("baseline", "candidate"):
            spec = cfg.get(name, {})
            adapter = spec.get("adapter")
            if isinstance(adapter, dict):
                path = Path(resolve_local_spec(spec, source_root)["adapter"]["module"])
                if sha(path) != adapter["source_sha256"]:
                    raise ValueError("External adapter source changed")
                target = directory / "sources" / "external" / (adapter["source_sha256"] + ".py")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        counter = len(state["stages"])
        proofs = {}
        preflight_oom = {}

        def launch_group(group, group_index):
            nonlocal counter
            lifecycle_id = f"worker-{group_index:05d}"
            rows = data if cfg["mode"] == "quality" else data[group["bucket"]]
            input_path = private / (lifecycle_id + ".inputs.json")
            write(input_path, rows)
            targets = []
            for order, stage in enumerate(group["stages"]):
                target = directory / "jobs" / f"{counter:05d}"
                counter += 1
                target.mkdir(parents=True)
                job = {**stage, "seed": cfg["seed"], "lifecycle_id": lifecycle_id, "stage_order": order,
                       "resolved_path": str(directory / "resolved_run.json"), "resolved_sha256": state["resolved_sha256"],
                       "private_config_path": str(private_config), "private_config_sha256": private_config_sha,
                       **local_sources,
                       "input_path": str(input_path), "input_file_sha256": sha(input_path)}
                key = (job["variant"], job.get("bucket"), job.get("batch_size"))
                if job["stage"] == "preflight":
                    proofs[key] = target / "result.json"
                elif job["stage"] == "latency":
                    job["preflight_path"] = str(proofs[key])
                write(target / "job.json", job)
                targets.append(target)
            manifest_path = private / (lifecycle_id + ".json")
            write(manifest_path, {"stage": "group", "variant": group["variant"], "lifecycle_id": lifecycle_id,
                                  "group_index": group_index, "main_batches": group["main_batches"],
                                  "jobs": [str(t / "job.json") for t in targets]})
            interruption = None
            launch_error = None
            # A later confirm segment cannot use a failed preflight. Retain
            # its frozen jobs, without starting another copy of the model.
            dependency = (group["variant"], group.get("bucket"), group.get("batch_size"))
            blocked = preflight_oom.get(dependency) if group["stages"][0]["stage"] == "latency" else None
            if not blocked:
                try:
                    launch_command([python, ROOT / "tools/benchmark.py", "_worker_v4", "--job", manifest_path],
                                   private / (lifecycle_id + ".log"))
                except (Exception, KeyboardInterrupt) as error:
                    launch_error = error
                    if isinstance(error, (TimeoutError, KeyboardInterrupt)):
                        interruption = error
            failed = False
            for target in targets:
                job = read(target / "job.json")
                if (target / "result.json").exists():
                    result = read(target / "result.json")
                else:
                    result = {"result_version": RESULT_VERSION, "job": job, "resolved_sha256": state["resolved_sha256"]}
                if blocked:
                    result.update(status="not_run", reason="preflight_oom", preflight_sha256=blocked)
                elif result.get("status") in (None, "running"):
                    status = "not_run" if failed else "timeout" if isinstance(launch_error, TimeoutError) else "failed"
                    result.update(status=status, error_type=type(launch_error).__name__ if launch_error else "IncompleteWorker")
                failed |= result["status"] != "passed"
                write(target / "result.json", result)
                ledger = {"path": str(target.relative_to(directory)), "stage": job["stage"],
                          "variant": job["variant"], "status": result["status"]}
                if result.get("cuda_oom") and launch_error is None and result.get("cleanup_complete"):
                    ledger.update(controlled_exit=True, result_sha256=sha(target / "result.json"))
                    if job["stage"] == "preflight" and result["status"] == "oom":
                        preflight_oom[dependency] = ledger["result_sha256"]
                state["stages"].append(ledger)
            write(directory / "status.json", state)
            if interruption is not None:
                raise interruption
            if launch_error is not None and not failed:
                raise launch_error
        for group_index, group in enumerate(groups[skip:], start=skip):
            launch_group(group, group_index)
        state["status"] = "completed"
    except BaseException as error:
        cli_events.failure(error)
        state.update(status="timeout" if isinstance(error, TimeoutError) else "failed", error_type=type(error).__name__)
        if isinstance(error, ReferenceMismatch):
            state["diagnostic_code"] = error.code
    finally:
        state["seconds"] = time.monotonic() - start
        write(directory / "status.json", state)
        if (directory / "resolved_run.json").exists():
            try:
                cli_events.stage("report")
                from .v4_report import build
                summary = build(directory)
                if state["status"] == "completed":
                    state["status"] = summary["status"]
                for key in ("coverage", "excluded_cells", "acceptance_version", "result_version",
                            "all_available_cells_faster", "all_available_cells_meet_threshold", "verdict_status"):
                    if key in summary:
                        state[key] = summary[key]
                write(directory / "status.json", state)
            except Exception as error:
                cli_events.failure(error)
                state["report_error_type"] = type(error).__name__
                if state["status"] == "completed":
                    state["status"] = "failed"
                write(directory / "status.json", state)
        cli_events.stage("archive")
        finish_archive(directory, state, directory / "status.json")
    return state
