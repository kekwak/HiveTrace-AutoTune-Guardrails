"""Immutable snapshots and non-executable reference evidence."""
from contextlib import contextmanager
import importlib.metadata
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import site
import subprocess
import sys
import tempfile
import time
import zipfile

from .core import CLI_PACKAGE, ROOT, digest, read, sha, write
from .v4_config import (MONITOR_VERSION, PROTOCOL_VERSION, LEGACY_PROTOCOL_VERSION,
                        PROFILE_TRACES, ConfigurationError, supported_result)


def auth_check(config):
    from .v4_config import validate_config
    from huggingface_hub import HfApi, get_token, get_hf_file_metadata, hf_hub_url
    cfg = validate_config(config)
    token = get_token()
    result = {"status": "failed", "credential_available": bool(token), "weights_downloaded": False,
              "gpu_checked": False}
    try:
        for name in ("baseline", "candidate"):
            if name not in cfg:
                continue
            source = cfg[name]["weights"]
            if "repo" not in source:
                continue
            info = HfApi().model_info(source["repo"], revision=source["revision"], token=token)
            if info.sha != source["revision"]:
                raise ConfigurationError("HF source resolved to a different revision")
            filename = next(f.rfilename for f in info.siblings if f.rfilename.endswith((".safetensors", ".bin", ".pt")))
            get_hf_file_metadata(hf_hub_url(source["repo"], filename, revision=source["revision"]), token=token)
        result.update(status="passed", access="pinned_config_and_weight_metadata")
    except Exception as error:
        result["error_type"] = type(error).__name__
    return result


def immutable(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return sha(path)


def source_path(name):
    prefix = "src/guardrail_tuner/"
    if name.startswith(prefix):
        return CLI_PACKAGE / name[len(prefix):]
    return ROOT / name


def source_inventory():
    paths = [ROOT / "tools/benchmark.py", ROOT / "tools/check_v4_monitoring.py"]
    paths.append(ROOT / 'tools/u1_cli_worker.py')
    for directory in ("u1_benchmark", "experiments", "speed_dataset"):
        paths.extend((ROOT / directory).rglob("*.py"))
    paths.extend(ROOT / "followup" / name for name in (
        "__init__.py", "onnx_service.py", "prepare.py", "runtime.py", "team_halo.py",
        "team_lock.py", "team_skeleton.py", "team_smoke.py"))
    inventory = {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))
                 if p.is_file() and "__pycache__" not in p.parts}
    inventory.update({f"src/guardrail_tuner/{p.name}": sha(p) for p in sorted(CLI_PACKAGE.glob("*.py"))})
    return inventory


def check_sources(expected):
    if source_inventory() != expected:
        raise ConfigurationError("Measurement source inventory changed")


def runtime():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; CPU fallback is forbidden")
    gpu = torch.cuda.get_device_properties(0)
    query = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,driver_version", "--format=csv,noheader,nounits"],
                           text=True, capture_output=True, timeout=20, check=True)
    first = next(line for line in query.stdout.splitlines() if line.split(",")[0].strip() == "0")
    _, uuid, driver = [s.strip() for s in first.split(",")]
    packages = {p.metadata["Name"].lower().replace("_", "-"): p.version
                for p in importlib.metadata.distributions() if p.metadata.get("Name")}
    return {"gpu": gpu.name, "vram_bytes": gpu.total_memory, "gpu_uuid": uuid, "driver": driver,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "python": platform.python_version(), "packages": packages,
            "cpu_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "host_sha256": digest(platform.node()), "pid": os.getpid(), "timestamp": time.time(),
            "monitor_method": MONITOR_VERSION, "visible_device": 0}


def environment_identity(value):
    return {k: v for k, v in value.items() if k not in {"gpu_uuid", "host_sha256", "pid", "timestamp", "session_id"}}


def assert_environment(actual, expected):
    if environment_identity(actual) != environment_identity(expected):
        raise ConfigurationError("Worker environment differs from resolved environment")


def check_requested_lock(cfg):
    """Bind a custom installation to its immutable lock before importing model code."""
    requested = cfg.get("environment_lock")
    folder = Path(cfg["environment"]) / "setup"
    saved = folder / "profile.json"
    custom = saved.is_file() and read(saved).get("custom_lock")
    if custom:
        state = read(folder / "status.json")
        if (not requested or state.get("status") != "installed" or not state.get("inventory_verified")
                or state.get("lock_sha256") != requested["sha256"]):
            raise ConfigurationError("Custom environment requires its verified environment_lock")
    if requested and (sha(requested["path"]) != requested["sha256"]
                      or sha(folder / "lock.json") != requested["sha256"]):
        raise ConfigurationError("Requested and installed locks differ")


def configure_gpu(environment):
    from .environment import expected_lock, extended_gpu, profile
    from followup.team_lock import verify_inventory
    import random
    import numpy as np
    import torch
    selected = profile(environment)
    if sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != (Path(environment) / "venv").resolve():
        raise RuntimeError("Expected the selected isolated environment")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    name = torch.cuda.get_device_name(0)
    if not (name in ("Tesla T4", "NVIDIA T4") if selected == "team-t4" else extended_gpu(name, selected)):
        raise RuntimeError("GPU does not match installed environment profile")
    packages = {p.metadata["Name"]: p.version for p in importlib.metadata.distributions() if p.metadata.get("Name")}
    verify_inventory(expected_lock(environment), packages)
    if read(Path(environment) / "setup/lock.json") != expected_lock(environment):
        raise ConfigurationError("Installed lock does not match the selected profile")
    if platform.system() != "Linux" or platform.python_version_tuple()[:2] != ("3", "13"):
        raise RuntimeError("Pinned environment requires Linux/Python 3.13")
    if torch.version.cuda != "13.0" or torch.backends.cudnn.version() != 91900:
        raise RuntimeError("Pinned CUDA/cuDNN mismatch")
    builtins = [p for base in site.getsitepackages()
                for p in Path(base).glob("nvidia/cu13/lib/libnvrtc-builtins.so.13.0")]
    if not builtins:
        raise RuntimeError("CUDA 13 NVRTC builtins missing")
    ctypes.CDLL(str(builtins[0]), mode=ctypes.RTLD_GLOBAL)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    return runtime()


@contextmanager
def reference_folder(path):
    path = Path(path).resolve()
    if path.is_dir():
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="u1-reference-") as folder:
        root = Path(folder).resolve()
        with zipfile.ZipFile(path) as archive:
            if sum(entry.file_size for entry in archive.infolist()) > 2 * 1024**3:
                raise ConfigurationError("Reference evidence archive too large")
            for entry in archive.infolist():
                target = (root / entry.filename).resolve()
                if not target.is_relative_to(root) or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ConfigurationError("Unsafe archive member")
                if target.name == "archive_status.json" and (
                        entry.is_dir() or (entry.external_attr >> 16) & 0o170000 not in (0, 0o100000)):
                    raise ConfigurationError("Invalid archive receipt")
                # Only profile evidence is needed alongside JSON. Keep gzip
                # bytes opaque; never expand trace payloads during replay.
                profile = (target.name in PROFILE_TRACES and target.parent.name.isdecimal()
                           and target.parent.parent.name == "jobs")
                if entry.is_dir() or (target.suffix not in {".json", ".jsonl"} and not profile):
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise ConfigurationError("Ambiguous duplicate archive member")
                with archive.open(entry) as source, target.open("xb") as dest:
                    shutil.copyfileobj(source, dest)
        yield root


def _read_reference(path):
    with reference_folder(path) as root:
        summary = root / "summary.json"
        if not summary.is_file() or summary.is_symlink():
            raise ConfigurationError("Reference summary missing or unsafe")
        resolved = read(root / "resolved_run.json")
        state = read(root / "status.json")
        if not supported_result(resolved):
            raise ReferenceMismatch("reference_format_unsupported")
        if state.get("resolved_sha256") != sha(root / "resolved_run.json"):
            raise ConfigurationError("Reference snapshot checksum mismatch")
        cfg = resolved["config"]
        if (cfg["mode"] != "baseline" or cfg.get("pilot")
                or state.get("status") not in ("baseline_complete", "baseline_partial_oom")):
            raise ConfigurationError("Reference must be a complete full baseline")
        from .v4_report import build
        verified = build(root, save=False)
        if (verified.get("status") != state["status"] or verified.get("verdict_status") == "unstable"
                or (state["status"] == "baseline_partial_oom" and resolved["result_version"] != 6)):
            raise ConfigurationError("Reference evidence is incomplete")
        evidence = {}
        from .v4_resume import PARENT_FILES
        for p in sorted(root.rglob("*")):
            rel = str(p.relative_to(root))
            if p.is_file() and not p.is_symlink() and (rel in {"resolved_run.json", "status.json", "summary.json"}
                    or ("resume" in resolved and rel in PARENT_FILES)
                    or rel.startswith("jobs/") and p.name in {"job.json", "result.json"}):
                evidence[rel] = p.read_text()
        identity = sha(path) if Path(path).is_file() else digest(evidence)
        _project_reference(evidence, resolved, verified.get("precision"))
        return {"resolved": resolved, "files": evidence, "excluded_cells": verified.get("excluded_cells", []),
                "resume": verified.get("resume"),
                "sha256": identity}


def _project_reference(files, resolved, verified_precision):
    """Sanitize the verified legacy copy only. Keep the original reference identity."""
    from .v4_privacy import (TENSOR_ROLE_ENCODING, clean_backend_proof, clean_evidence, clean_metadata, private_values,
                             public_external, public_monitoring, public_precision)
    from .v4_resume import PARENT_FILES

    private = private_values([], resolved["config"]["baseline"])

    def project(snapshot, job_names):
        cfg = snapshot["config"]
        baseline = public_external(cfg["baseline"], archived=True)
        check = snapshot.get("monitoring_validation")
        monitoring = public_monitoring(check, environment_identity(snapshot["environment"]))
        # Never infer the encoding from a role's spelling: legacy adapters
        # could use literal names that look like the new aliases.
        changed_roles = False
        if "tensor_role_encoding" not in snapshot:
            for name in job_names:
                result_name = name.removesuffix("job.json") + "result.json"
                if result_name not in files:  # Optional legacy memory evidence.
                    continue
                result = json.loads(files[result_name])
                passport = result.get("metadata", {}).get("precision")
                if passport and public_precision(passport) != passport:
                    changed_roles = True
                    break
        if baseline == cfg["baseline"] and monitoring == check and not changed_roles:
            return False
        cfg["baseline"] = baseline
        snapshot["monitoring_validation"] = monitoring
        snapshot["tensor_role_encoding"] = TENSOR_ROLE_ENCODING
        return True

    # Changing a snapshot changes the hashes in its jobs and preflight proofs.
    # Rebind only these links, never the measurements or original files.
    def save(name, value):
        files[name] = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        return hashlib.sha256(files[name].encode()).hexdigest()

    def rebind(snapshot, ledger, job_names, encoded):
        state = json.loads(files[ledger])
        state["resolved_sha256"] = snapshot
        proofs = {}
        for name in sorted(job_names):
            job = json.loads(files[name])
            result_name = name.removesuffix("job.json") + "result.json"
            if result_name not in files and job["stage"] == "memory" and resolved["result_version"] == 4:
                job["resolved_sha256"] = snapshot
                save(name, job)
                continue
            result = json.loads(files[result_name])
            if "metadata" in result:
                result["metadata"] = clean_metadata(result["metadata"], private, encoded=encoded)
            for field in ("backend_proof", "size"):
                if field in result and private:
                    clean = clean_backend_proof if field == "backend_proof" else clean_evidence
                    result[field] = clean(result[field], private)
            old_hash = hashlib.sha256(files[result_name].encode()).hexdigest()
            job["resolved_sha256"] = result["resolved_sha256"] = snapshot
            for record in (job, result):
                if record.get("preflight_sha256") in proofs:
                    record["preflight_sha256"] = proofs[record["preflight_sha256"]]
            result["job"] = job
            save(name, job)
            new_hash = save(result_name, result)
            if job["stage"] == "preflight":
                proofs[old_hash] = new_hash
            stage = state["stages"][int(Path(name).parent.name)]
            if "result_sha256" in stage:
                stage["result_sha256"] = new_hash
        return save(ledger, state)

    encoded = "tensor_role_encoding" in resolved
    summary = json.loads(files["summary.json"])
    if not isinstance(summary, dict):
        raise ValueError("Invalid reference summary")
    # The saved summary may predate role encoding, or have been rebuilt since.
    # Reuse the projection from verified workers instead of hashing aliases twice.
    refresh_precision = "precision" in summary and summary["precision"] != verified_precision
    jobs = {name for name in files if name.endswith("/job.json")}
    changed = False
    if "resume" in resolved:
        resume = resolved["resume"]
        jobs.difference_update(resume["files"])
        parent = json.loads(files[PARENT_FILES[0]])
        private.extend(private_values([], parent["config"]["baseline"]))
        inherited = [name for name in resume["files"] if name.endswith("/job.json")]
        parent_encoded = "tensor_role_encoding" in parent
        if project(parent, inherited):
            changed = True
            resume["parent_sha256"] = save(PARENT_FILES[0], parent)
            resume["state_sha256"] = rebind(resume["parent_sha256"], PARENT_FILES[1], inherited,
                                            parent_encoded)
            resume["files"] = {k: hashlib.sha256(files[k].encode()).hexdigest() for k in resume["files"]}
    if project(resolved, jobs) or changed:
        snapshot = save("resolved_run.json", resolved)
        rebind(snapshot, "status.json", jobs, encoded)
        for worker in summary.get("worker_evidence", []):
            if "size" in worker and private:
                worker["size"] = clean_evidence(worker["size"], private)
        summary["resolved_sha256"] = snapshot
        changed = True
    if refresh_precision:
        summary["precision"] = verified_precision
    if changed or refresh_precision:
        save("summary.json", summary)


class ReferenceMismatch(ConfigurationError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def read_reference(path):
    try:
        return _read_reference(path)
    except ReferenceMismatch:
        raise
    except (ValueError, OSError, KeyError, TypeError, zipfile.BadZipFile) as error:
        raise ReferenceMismatch("reference_invalid") from error


def check_reference(cfg, reference, sources, inputs, environment=None):
    from .v4_privacy import public_config
    cfg = public_config(cfg)
    old = reference["resolved"]
    if not isinstance(sources, dict) or not sources:
        raise ReferenceMismatch("reference_configuration_differs")
    previous = old["config"]
    keys = ("baseline", "buckets", "batch_sizes_by_bucket", "seed")
    if any(previous[k] != cfg[k] for k in keys):
        raise ReferenceMismatch("reference_configuration_differs")
    if (old.get("result_version") == 6 and
            previous.get("environment_lock", {}).get("sha256") != cfg.get("environment_lock", {}).get("sha256")):
        raise ReferenceMismatch("reference_environment_differs")
    if not supported_result(old):
        raise ReferenceMismatch("reference_format_unsupported")
    if old["input_indices"] != inputs:
        raise ReferenceMismatch("reference_inputs_differ")
    if previous["data"]["manifest_sha256"] != cfg["data"]["manifest_sha256"]:
        raise ReferenceMismatch("reference_corpus_differs")
    if environment is not None:
        if environment.get("gpu") != old["environment"].get("gpu"):
            raise ReferenceMismatch("reference_gpu_differs")
        if environment_identity(environment) != environment_identity(old["environment"]):
            raise ReferenceMismatch("reference_environment_differs")
    return {"status": "compatible", "reference_result_version": old["result_version"],
            **({"resume": reference["resume"]} if reference.get("resume") else {}),
            "reference_protocol": old["protocol_version"],
            "lifecycle_differs": old["protocol_version"] == LEGACY_PROTOCOL_VERSION,
            "source_inventory_differs": old["source_inventory"] != sources,
            "baseline_repeated": False,
            "warnings": ["reference_uses_fresh_process_per_series"] if old["protocol_version"] == LEGACY_PROTOCOL_VERSION else []}


def copy_reference(reference, directory):
    for name, value in reference["files"].items():
        target = Path(directory) / "reference" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x") as stream:
            stream.write(value)
    write(Path(directory) / "reference.json", {"sha256": reference["sha256"],
          "files": {name: sha(Path(directory) / "reference" / name) for name in reference["files"]}})
