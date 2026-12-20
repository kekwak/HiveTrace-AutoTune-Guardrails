"""Resume a stopped v6 baseline at a whole worker boundary, never within A/A."""

import hashlib
import shutil
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from .core import digest, sha, write
from .v4_evidence import ReferenceMismatch, assert_environment, reference_folder
from .v4_privacy import public_config

# No model, preparer, worker, timer, scheduling or sampler changes are permitted.
ORCHESTRATION = {
    "tools/benchmark.py",
    "u1_benchmark/v4_runner.py",
    "u1_benchmark/v4_report.py",
    "u1_benchmark/v4_evidence.py",
    "u1_benchmark/v4_resume.py",
}
# The archiver always retains *.input.json, including inside a search reference.
PARENT_FILES = (
    "resume/resolved_run.input.json",
    "resume/status.input.json",
    "resume/sources.input.json",
)


def _require(condition, code="resume_invalid"):
    if not condition:
        raise ReferenceMismatch(code)


def _compatible(parent, cfg, sources, indices, manifest_sha):
    old = parent["config"]
    for settings in (old, cfg):
        _require(
            settings["mode"] == "baseline"
            and not settings["pilot"]
            and not settings["profile_trace"]
            and "candidate" not in settings,
            "resume_mode",
        )
    _require(
        parent["result_version"] == 6
        and "resume" not in parent
        and not parent.get("excluded_cells"),
        "resume_mode",
    )
    _require(
        all(
            old[k] == cfg[k]
            for k in ("baseline", "comparison", "buckets", "batch_sizes_by_bucket", "seed")
        ),
        "reference_configuration_differs",
    )
    _require(
        old.get("environment_lock", {}).get("sha256")
        == cfg.get("environment_lock", {}).get("sha256"),
        "reference_environment_differs",
    )
    _require(
        old["data"]["manifest_sha256"] == cfg["data"]["manifest_sha256"]
        and parent["data_manifest_sha256"] == manifest_sha,
        "reference_corpus_differs",
    )
    _require(indices == parent["input_indices"], "reference_inputs_differ")
    previous = parent["source_inventory"]
    _require(
        all(
            previous.get(k) == sources.get(k)
            for k in (sources.keys() | previous.keys()) - ORCHESTRATION
        ),
        "resume_sources_differ",
    )


def _prefix(parent, state):
    interrupted = state.get("status") in ("timeout", "interrupted") or (
        state.get("status") == "failed"
        and state.get("error_type") in ("KeyboardInterrupt", "TimeoutError")
    )
    _require(interrupted, "resume_not_interrupted")
    groups = parent["execution_groups"]
    ledger = state["stages"]
    start = 0
    for i, group in enumerate(groups):
        end = start + len(group["stages"])
        for n, stage in enumerate(group["stages"], start):
            if n >= len(ledger):
                break
            entry = ledger[n]
            _require(
                entry["path"] == f"jobs/{n:05d}"
                and entry["stage"] == stage["stage"]
                and entry["variant"] == stage["variant"]
            )
        if end > len(ledger) or any(s["status"] != "passed" for s in ledger[start:end]):
            _require(i > 0 and len(ledger) <= end)
            return i, start, end
        start = end
    raise ReferenceMismatch("resume_not_interrupted")


def _summary(groups, count, session):
    keys = [f"{g['bucket']}/{g['batch_size']}" for g in groups]
    return {
        "reused_cells": keys[:count],
        "pending_cells": keys[count:],
        "parent_session_id": session,
        "between_session_drift_checked": False,
    }


def _hashes(root, n):
    from .v4_report import safe

    return {
        f"jobs/{i:05d}/{filename}": sha(safe(root, f"jobs/{i:05d}/{filename}"))
        for i in range(n)
        for filename in ("job.json", "result.json")
    }


def resume_digest(path):
    """Record on receipt, independently of the copy later used to resume."""
    from .v4_report import safe

    root = Path(path).resolve()
    if root.is_file():
        return sha(root)
    files = ["resolved_run.json", "status.json"]
    for job in sorted(safe(root, "jobs").glob("*/job.json")):
        files.append(str(job.relative_to(root)))
        result = job.with_name("result.json")
        if result.exists():
            files.append(str(result.relative_to(root)))
    return digest({name: sha(safe(root, name)) for name in files})


def _changed(previous, sources):
    return {k: v for k, v in previous.items() if k in ORCHESTRATION and sources.get(k) != v}


def _verify_sources(saved, expected):
    _require(isinstance(saved, dict) and saved.keys() == expected.keys())
    for name, value in saved.items():
        _require(
            isinstance(value, str) and hashlib.sha256(value.encode()).hexdigest() == expected[name]
        )


def _old_sources(path, expected):
    """Read only known orchestration files as inert UTF-8, never import them."""
    from .v4_report import safe

    if path.is_dir():
        saved = {k: safe(path, "sources/" + k).read_bytes().decode() for k in expected}
    else:
        with ZipFile(path) as archive:
            saved = {k: archive.read("sources/" + k).decode() for k in expected}
    _verify_sources(saved, expected)
    return saved


def prepare(path, cfg, sources, indices, manifest, destination=None, *, expected_sha256):
    """Validate original bytes before any GPU work. Only copy the approved prefix."""
    from .v4_report import ARTIFACT_ERRORS, Evidence, _cell, read, safe

    try:
        path = Path(path).resolve()
        _require(
            expected_sha256 and resume_digest(path) == expected_sha256, "resume_checksum_mismatch"
        )
        with reference_folder(path) as root:
            old = Evidence(root)
            parent, state = old.resolved, old.state
            _compatible(parent, public_config(cfg), sources, indices, digest(manifest))
            _require(
                parent["variant_identities"]["baseline"] == digest(cfg["baseline"]),
                "reference_configuration_differs",
            )
            count, start, end = _prefix(parent, state)
            _require(len(state["stages"]) <= len(old.jobs) <= end)
            _require(all(p.parent.name == f"{i:05d}" for i, p in enumerate(old.paths)))
            # The final worker may have checkpointed more rows than the coordinator
            # recorded. A model failure or OOM is not a reason to retry the cell.
            stopped = False
            for i in range(start, len(old.jobs)):
                target = safe(root, old.paths[i].with_name("result.json"))
                value = read(target) if target.exists() else {}
                status = value.get("status")
                if i < len(state["stages"]):
                    _require(status == state["stages"][i]["status"])
                if status == "passed":
                    _require(not stopped)
                    continue
                _require(
                    status in (None, "running", "timeout", "not_run")
                    or (
                        status == "failed"
                        and value.get("error_type") in ("KeyboardInterrupt", "TimeoutError")
                    )
                )
                stopped = True
            _require(stopped or len(old.jobs) < end)
            hashes = _hashes(root, start)
            for group in parent["execution_groups"][:count]:
                cell = _cell(old, group["bucket"], group["batch_size"])
                _require(cell["complete"] and cell["verdict_status"] == "unchanged")
            saved = _old_sources(path, _changed(parent["source_inventory"], sources))
            _require(resume_digest(path) == expected_sha256, "resume_checksum_mismatch")
            metadata = {
                "input_sha256": expected_sha256,
                "parent_sha256": old.sha,
                "state_sha256": sha(root / "status.json"),
                "files": hashes,
                **_summary(parent["execution_groups"], count, parent["session_id"]),
            }
            if destination is not None:
                for name, expected in {
                    **hashes,
                    PARENT_FILES[0]: old.sha,
                    PARENT_FILES[1]: metadata["state_sha256"],
                }.items():
                    target = destination / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    original = root / (
                        target.name.replace(".input.json", ".json")
                        if name in PARENT_FILES
                        else name
                    )
                    with original.open("rb") as src, target.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                    _require(sha(target) == expected)
                write(destination / PARENT_FILES[2], saved)
            return metadata, state["stages"][:start], parent["environment"]
    except ReferenceMismatch:
        raise
    except (*ARTIFACT_ERRORS, BadZipFile) as error:
        raise ReferenceMismatch("resume_invalid") from error


def verify_origin(evidence):
    """Replay the two snapshots offline. Job origin follows the prefix, not a worker claim."""
    from .v4_report import read, safe

    r = evidence.resolved
    info = r["resume"]
    snapshot, ledger, saved = [safe(evidence.root, name) for name in PARENT_FILES]
    _require(sha(snapshot) == info["parent_sha256"] and sha(ledger) == info["state_sha256"])
    parent, state = read(snapshot), read(ledger)
    _verify_sources(read(saved), _changed(parent["source_inventory"], r["source_inventory"]))
    _require(
        state["resolved_sha256"] == info["parent_sha256"]
        and r["session_id"] != parent["session_id"]
    )
    _compatible(
        parent, r["config"], r["source_inventory"], r["input_indices"], r["data_manifest_sha256"]
    )
    assert_environment(parent["environment"], r["environment"])
    for key in (
        "schema_version",
        "protocol_version",
        "result_version",
        "acceptance_version",
        "variant_identities",
        "cache_policy",
        "schedule",
        "execution_groups",
    ):
        _require(parent[key] == r[key])
    count, n, _ = _prefix(parent, state)
    _require(evidence.state["stages"][:n] == state["stages"][:n])
    _require(info["files"] == _hashes(evidence.root, n))
    summary = _summary(r["execution_groups"], count, parent["session_id"])
    _require(all(info[k] == v for k, v in summary.items()))
    return n, summary
