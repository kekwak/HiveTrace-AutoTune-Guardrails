"""Synthetic historical evidence, not historical GPU acceptance claims.

Reuse the sanitized v4 archive builder rather than storing megabytes of repeated
batches. v5's reuse protocol/cache/lifecycle structure was checked against the
public ProtectAI baseline ZIP in the original checkout; all timings, identities
and expected results here are synthetic. Resume and controlled OOM are exercised
by test_u1_resume.py and test_u1_capacity.py, respectively.
"""

import shutil
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
import test_u1_v4_report as archive_fixture

from u1_benchmark import v4_config, v4_evidence, v4_runner
from u1_benchmark.core import read, sha, write
from u1_benchmark.v4_planning import execution_plan, group_identity, schedule
from u1_benchmark.v4_report import build, table

PROTOCOLS = {
    4: "u1-static-batch-v4",
    5: "u1-static-batch-v4-reuse-v1",
    6: "u1-static-batch-v4-reuse-v1",
}
CACHE_POLICY = {
    "runtime": "retain_within_worker",
    "request_state": "independent",
    "disk_compiler": "worker_private",
    "filesystem": "uncontrolled",
    "empty_cache_between_stages": False,
}


def baseline(root, version):
    """Build one full 400-input cell; freeze historical fields explicitly."""

    def historical_schedule(cfg, data, **_):
        return schedule(cfg, data, protocol_version=PROTOCOLS[version])

    with patch.object(archive_fixture, "schedule", side_effect=historical_schedule):
        archive = archive_fixture.Archive(root)
    archive.resolved.update(result_version=version, protocol_version=PROTOCOLS[version])
    if version != 4:
        _, groups = execution_plan(archive.cfg, archive.data, protocol_version=PROTOCOLS[version])
        archive.resolved.update(
            cache_policy=deepcopy(CACHE_POLICY),
            execution_groups=[group_identity(g) for g in groups],
        )
        stages = [
            (i, order, stage)
            for i, group in enumerate(groups)
            for order, stage in enumerate(group["stages"])
        ]
        assert len(stages) == len(archive.workers) == 8
        for path, (group, order, stage) in zip(archive.workers, stages, strict=True):
            job = read(path / "job.json")
            assert all(job.get(key) == value for key, value in stage.items())
            identity = {"lifecycle_id": f"worker-{group:05d}", "stage_order": order}
            job.update(identity)
            write(path / "job.json", job)
            value = read(path / "result.json")
            value.update(identity, cache_policy=deepcopy(CACHE_POLICY), load_owner=order == 0)
            write(path / "result.json", value)
    if version == 6:
        archive.resolved["acceptance_version"] = 1
    for path in archive.workers:
        value = read(path / "result.json")
        write(path / "result.json", dict(value, result_version=version))
    archive.state["status"] = "baseline_complete"
    archive.refreeze()
    # Deliberately not an oracle: readers must recompute from worker evidence.
    write(root / "summary.json", {"status": "forged_cached_summary", "complete": False})
    return archive


def pack_and_remove(root):
    target = root.with_suffix(".zip")
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*.json")):
            archive.write(path, str(path.relative_to(root)))
        archive.writestr("sources/archived.py", "raise AssertionError('must not execute')\n")
    shutil.rmtree(root)
    return target


def fingerprint(root):
    return {str(p.relative_to(root)): sha(p) for p in root.rglob("*") if p.is_file()}


@contextmanager
def offline():
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline replay attempted live source/data/runtime access")

    with (
        patch.object(v4_runner, "inputs", side_effect=forbidden),
        patch.object(v4_evidence, "source_inventory", side_effect=forbidden),
        patch.object(v4_evidence, "configure_gpu", side_effect=forbidden),
        patch.object(v4_config, "validate_config", side_effect=forbidden),
    ):
        yield


@pytest.mark.parametrize("version", [4, 5, 6])
def test_historical_directory_and_zip_replay_same_numbers(tmp_path, version):
    archive = baseline(tmp_path / f"v{version}", version)
    phases = [job["phase"] for job in archive.resolved["schedule"]]
    assert phases == (
        ["aa"] * 4 + ["baseline"] * 3 if version == 4 else ["baseline"] * 3 + ["aa"] * 4
    )
    before = fingerprint(archive.root)
    with offline():
        result = build(archive.root, save=False)
    assert result["status"] == "baseline_complete", result["errors"]
    assert result["complete"] is True
    assert result["result_version"] == version
    assert result["protocol_version"] == PROTOCOLS[version]
    cell = result["cells"]["custom/4"]
    assert cell["p50"]["baseline_ms"] == cell["p95"]["baseline_ms"] == 10
    assert cell["p95"]["baseline_interval_95_ms"] == [10, 10]
    assert cell["baseline_series_p95_ms"] == [10, 10, 10]
    assert result["memory_status"] == "unavailable"
    if version > 4:
        assert result["model_loads"] == 1
        assert result["monitoring_is_acceptance_gate"] is False
    assert fingerprint(archive.root) == before
    target = pack_and_remove(archive.root)
    original = target.read_bytes()
    # No original directory, live corpus or archived executable is available.
    with offline():
        assert build(target, save=False) == result
    assert target.read_bytes() == original


@pytest.mark.parametrize("version", [4, 5, 6])
@pytest.mark.parametrize("kind", ["directory", "zip"])
def test_real_reference_compatibility_and_changed_data(tmp_path, version, kind):
    archive = baseline(tmp_path / "baseline", version)
    source = archive.root if kind == "directory" else pack_and_remove(archive.root)
    before = sha(source) if source.is_file() else fingerprint(source)
    with offline():
        reference = v4_evidence.read_reference(source)
    cfg = deepcopy(archive.cfg)
    cfg.update(mode="search", candidate=deepcopy(cfg["baseline"]), baseline_ref=str(source))
    inputs = reference["resolved"]["input_indices"]
    environment = reference["resolved"]["environment"]
    sources = {"new/package.py": "e" * 64}
    compatible = v4_evidence.check_reference(cfg, reference, sources, inputs, environment)
    assert compatible["status"] == "compatible"
    assert compatible["reference_result_version"] == version
    assert compatible["baseline_repeated"] is False
    assert compatible["source_inventory_differs"] is True
    assert compatible["lifecycle_differs"] is (version == 4)
    assert compatible["warnings"] == (
        ["reference_uses_fresh_process_per_series"] if version == 4 else []
    )
    for field, code in (
        ("seed", "reference_configuration_differs"),
        ("grid", "reference_configuration_differs"),
        ("baseline", "reference_configuration_differs"),
        ("manifest", "reference_corpus_differs"),
        ("input_hash", "reference_inputs_differ"),
        ("input_length", "reference_inputs_differ"),
        ("environment", "reference_environment_differs"),
    ):
        changed_cfg, changed_inputs, changed_env = map(deepcopy, (cfg, inputs, environment))
        if field == "seed":
            changed_cfg["seed"] += 1
        elif field == "grid":
            changed_cfg["batch_sizes_by_bucket"]["custom"] = [2]
        elif field == "baseline":
            changed_cfg["baseline"]["scoring"]["threshold"] = 0.9
        elif field == "manifest":
            changed_cfg["data"]["manifest_sha256"] = "d" * 64
        elif field == "input_hash":
            changed_inputs["custom"][0]["input_sha256"] = "f" * 64
        elif field == "input_length":
            changed_inputs["custom"][0]["total_tokens"] += 1
        else:
            changed_env["packages"]["engine"] = "changed"
        with pytest.raises(v4_evidence.ReferenceMismatch, match=f"^{code}$"):
            v4_evidence.check_reference(
                changed_cfg, reference, sources, changed_inputs, changed_env
            )
    assert (sha(source) if source.is_file() else fingerprint(source)) == before


@pytest.mark.parametrize("version", [4, 5, 6])
@pytest.mark.parametrize("damage", ["snapshot", "worker_version", "missing_result"])
def test_corrupted_archive_cannot_trust_cached_success(tmp_path, version, damage):
    archive = baseline(tmp_path / "baseline", version)
    write(archive.root / "summary.json", {"status": "baseline_complete", "complete": True})
    path = archive.worker()
    if damage == "snapshot":
        write(archive.root / "resolved_run.json", dict(archive.resolved, unexpected=True))
    elif damage == "worker_version":
        value = read(path / "result.json")
        write(path / "result.json", dict(value, result_version=3))
    else:
        (path / "result.json").unlink()
    source = pack_and_remove(archive.root)
    with offline():
        result = build(source, save=False)
    assert result["complete"] is False
    assert result["status"] != "baseline_complete"
    with offline(), pytest.raises(v4_evidence.ReferenceMismatch):
        v4_evidence.read_reference(source)
    with offline():
        indexed = table([source], tmp_path / "table.json")
    assert (indexed["rows"], indexed["omitted"]) == (0, 1)


@pytest.mark.parametrize("version", [4, 5, 6])
def test_version_number_alone_cannot_change_archival_acceptance(tmp_path, version):
    archive = baseline(tmp_path / "baseline", version)
    if version == 4:
        archive.resolved["protocol_version"] = PROTOCOLS[5]
    elif version == 5:
        archive.resolved["acceptance_version"] = 1
    else:
        del archive.resolved["acceptance_version"]
    # Rebind every checksum: rejection must be semantic, not incidental damage.
    archive.refreeze()
    with offline():
        result = build(archive.root, save=False)
    assert result["complete"] is False
    assert "unsupported_protocol" in result["errors"]


def test_table_does_not_pool_legacy_reuse_and_v6_acceptance(tmp_path):
    sources = [pack_and_remove(baseline(tmp_path / f"v{v}", v).root) for v in (4, 5, 6)]
    with offline():
        result = table(sources, tmp_path / "table.json")
    assert (result["status"], result["rows"], result["omitted"]) == ("completed", 3, 0)
    assert len(result["groups"]) == 3
    identities = {
        (g["identity"]["protocol_version"], g["identity"].get("acceptance_version"))
        for g in result["groups"].values()
    }
    assert identities == {(PROTOCOLS[4], None), (PROTOCOLS[5], None), (PROTOCOLS[6], 1)}
    for group in result["groups"].values():
        assert len(group["runs"]) == 1
        run = group["runs"][0]
        assert run["status"] == "baseline_complete"
        assert run["cells"]["custom/4"]["p95"]["baseline_ms"] == 10
