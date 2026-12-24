"""CLI joins authenticate frozen stage relationships without loading models."""

import shutil
from copy import deepcopy
from unittest.mock import patch

import pytest
from test_u1_v4_report import Archive

from guardrail_tuner.u1_bridge import display_report, offline_report
from u1_benchmark import cli_integration
from u1_benchmark.core import digest, read, sha, write
from u1_benchmark.v4_report import build


def evaluation(root, *, linked=False, external=False):
    baseline = Archive(root / "baseline")
    candidate = Archive(root / "candidate", "search")
    candidate.reference(baseline)
    config = deepcopy(candidate.cfg)
    stages = [{"name": name, "status": "completed"} for name in ("baseline", "candidate")]
    if linked:
        for item in stages:
            item["resolved_sha256"] = sha(root / item["name"] / "resolved_run.json")
    state = {
        "status": "completed",
        "baseline_reused": external,
        "stages": stages,
        "requested_config_sha256": digest(config),
    }
    if linked:
        state["external_baseline_ref"] = external
    write(root / "status.json", state)
    write(root / "requested_plan.json", {"config": config})
    return baseline, candidate


@pytest.mark.parametrize("field", ["mode", "baseline", "data", "batch_sizes_by_bucket"])
def test_requested_stage_contract_mismatch(tmp_path, field):
    root = tmp_path / "eval"
    _, candidate = evaluation(root)
    requested = read(root / "requested_plan.json")
    if field == "mode":
        candidate.resolved["config"]["mode"] = "confirm"
        candidate.refreeze()
    elif field == "baseline":
        requested["config"]["baseline"]["weights"]["sha256"] = "f" * 64
    elif field == "data":
        requested["config"]["data"]["manifest_sha256"] = "f" * 64
    else:
        requested["config"][field] = {"custom": [1]}
    write(root / "requested_plan.json", requested)
    with pytest.raises(ValueError):
        cli_integration.report(root, save=False)


def test_requested_pin_uses_config_not_manifest_header(tmp_path):
    root = tmp_path / "eval"
    baseline, candidate = evaluation(root)
    # The resolved header hashes the expanded manifest, not the requested pin.
    for archive in (baseline, candidate):
        archive.resolved["data_manifest_sha256"] = "e" * 64
        archive.refreeze()
    shutil.rmtree(candidate.root / "reference")
    candidate.reference(baseline)
    assert cli_integration.report(root, save=False)["complete"]


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("zipped", [False, True])
def test_reference_snapshot_must_be_actual_local_baseline(tmp_path, linked, zipped):
    root = tmp_path / "eval"
    _, candidate = evaluation(root, linked=linked)
    other = Archive(tmp_path / "other")
    other.resolved["session_id"] = "another-compatible-run"
    other.refreeze()
    shutil.rmtree(candidate.root / "reference")
    candidate.reference(other)
    assert build(candidate.root, save=False)["complete"]
    target = root
    if zipped:
        target = shutil.make_archive(str(root), "zip", root)
    with pytest.raises(ValueError, match="local baseline"):
        offline_report(target)


def test_external_reference_has_no_local_baseline_binding(tmp_path):
    root = tmp_path / "eval"
    evaluation(root, linked=True, external=True)
    assert cli_integration.report(root, save=False)["complete"]


def test_external_reference_must_match_pinned_manifest(tmp_path):
    root = tmp_path / "eval"
    _, candidate = evaluation(root, linked=True, external=True)
    candidate.resolved["reference_manifest_sha256"] = sha(candidate.root / "reference.json")
    candidate.refreeze()
    state = read(root / "status.json")
    state["stages"][1]["resolved_sha256"] = sha(candidate.root / "resolved_run.json")
    write(root / "status.json", state)
    shutil.rmtree(root / "baseline")
    assert offline_report(root)["complete"]
    other = Archive(tmp_path / "other")
    other.resolved["session_id"] = "another-compatible-run"
    other.refreeze()
    shutil.rmtree(candidate.root / "reference")
    candidate.reference(other)
    for source in (root, shutil.make_archive(str(root), "zip", root)):
        report = offline_report(source)
        assert not report["complete"]
        assert "reference_manifest_hash_mismatch" in report["candidate"]["errors"]


@pytest.mark.parametrize("status", ["completed", "running", "interrupted", "timeout", "failed"])
def test_unresolved_quality_cannot_be_replaced_after_failure(tmp_path, status):
    root = tmp_path / "eval"
    evaluation(root, linked=True)
    quality = Archive(tmp_path / "other", "quality")
    requested = read(root / "requested_plan.json")
    requested["stage_linkage_version"] = 1
    for key in ("quality_data", "quality_batch_sizes", "label_mapping"):
        requested["config"][key] = deepcopy(quality.cfg[key])
    write(root / "requested_plan.json", requested)
    state = read(root / "status.json")
    state["status"] = status
    state["stages"].append({"name": "quality", "status": "failed"})
    write(root / "status.json", state)
    write(root / "quality/status.json", {"status": "failed"})
    assert not offline_report(root)["complete"]
    shutil.rmtree(root / "quality")
    quality.root.rename(root / "quality")
    for source in (root, shutil.make_archive(str(root), "zip", root)):
        with pytest.raises(ValueError, match="Missing resolved stage digest for quality"):
            offline_report(source)


def test_same_config_different_run_rejected_by_outer_link(tmp_path):
    root = tmp_path / "eval"
    _, candidate = evaluation(root, linked=True)
    candidate.resolved["session_id"] = "different-run"
    candidate.refreeze()
    assert build(candidate.root, save=False)["complete"]
    with pytest.raises(ValueError, match="Resolved stage identity"):
        cli_integration.report(root, save=False)


def test_requested_private_variant_identity_is_not_public_model_equality(tmp_path):
    root = tmp_path / "eval"
    _, candidate = evaluation(root)
    requested = read(root / "requested_plan.json")
    requested["variant_identities"] = {
        side: digest(requested["config"][side]) for side in ("baseline", "candidate")
    }
    write(root / "requested_plan.json", requested)
    candidate.resolved["variant_identities"] = {
        **requested["variant_identities"],
        "candidate": "f" * 64,
    }
    candidate.refreeze()
    with pytest.raises(ValueError, match="Requested variant identity"):
        cli_integration.report(root, save=False)


def test_corrupt_identity_cannot_leave_successful_live_result(tmp_path):
    baseline = Archive(tmp_path / "base")
    cfg = Archive(tmp_path / "contract", "search").cfg

    def runner(config, directory):
        candidate = Archive(directory, "search")
        candidate.reference(baseline)
        candidate.resolved["config"]["baseline"]["weights"]["sha256"] = "f" * 64
        candidate.refreeze()
        return {"status": "reference_pass"}

    result = cli_integration.evaluate(
        {"config": cfg}, tmp_path / "eval", baseline.root, runner=runner
    )
    assert result["status"] == "failed" and not result["complete"]
    assert read(tmp_path / "eval/status.json")["status"] == "failed"


@pytest.mark.parametrize("version", [4, 5])
def test_legacy_stage_without_variant_ids_remains_readable(tmp_path, version):
    root = tmp_path / "eval"
    evaluation(root)
    original = build

    def historical(path, save):
        result = original(path, save=save)
        result["result_version"] = version
        return result

    with patch("u1_benchmark.v4_report.build", side_effect=historical):
        assert offline_report(root)["complete"]


@pytest.mark.parametrize("field", ["quality_data", "quality_batch_sizes", "label_mapping"])
def test_quality_stage_contract_cannot_be_swapped(tmp_path, field):
    root = tmp_path / "eval"
    evaluation(root)
    quality = Archive(root / "quality", "quality")
    requested = read(root / "requested_plan.json")
    for key in ("quality_data", "quality_batch_sizes", "label_mapping"):
        requested["config"][key] = deepcopy(quality.cfg[key])
    if field == "quality_data":
        requested["config"][field]["manifest_sha256"] = "f" * 64
    elif field == "quality_batch_sizes":
        requested["config"][field] = [1]
    else:
        requested["config"][field]["labels"] = ["x", "y", "z"]
    write(root / "requested_plan.json", requested)
    assert build(quality.root, save=False)["complete"]
    with pytest.raises(ValueError, match="Requested"):
        cli_integration.report(root, save=False)


@pytest.mark.parametrize("remove", ["directory", "status"])
def test_missing_linked_quality_stage_is_incomplete(tmp_path, remove):
    root = tmp_path / "eval"
    evaluation(root, linked=True)
    quality = Archive(root / "quality", "quality")
    requested = read(root / "requested_plan.json")
    for key in ("quality_data", "quality_batch_sizes", "label_mapping"):
        requested["config"][key] = deepcopy(quality.cfg[key])
    write(root / "requested_plan.json", requested)
    state = read(root / "status.json")
    state["stages"].append(
        {
            "name": "quality",
            "status": "quality_complete",
            "resolved_sha256": sha(quality.root / "resolved_run.json"),
        }
    )
    write(root / "status.json", state)
    if remove == "directory":
        shutil.rmtree(quality.root)
    else:
        (quality.root / "status.json").unlink()
    assert not cli_integration.report(root, save=False)["complete"]


def test_candidate_resolution_failure_before_reference_is_incomplete(tmp_path):
    root = tmp_path / "eval"
    _, candidate = evaluation(root, linked=True)
    (candidate.root / "reference.json").unlink()
    state = read(candidate.root / "status.json")
    state["status"] = "failed"
    write(candidate.root / "status.json", state)
    result = cli_integration.report(root, save=False)
    assert not result["complete"]
    assert result["status"] == "incomplete"


@pytest.mark.parametrize("status", ["running", "interrupted", "timeout", "failed"])
@pytest.mark.parametrize("name", ["baseline", "candidate", "quality"])
@pytest.mark.parametrize("zipped", [False, True])
def test_stopped_unrecorded_stage_is_not_read(tmp_path, status, name, zipped):
    root = tmp_path / "eval"
    evaluation(root, linked=True)
    if name == "quality":
        Archive(root / name, "quality")
    requested = read(root / "requested_plan.json")
    requested["stage_linkage_version"] = 1
    write(root / "requested_plan.json", requested)
    state = read(root / "status.json")
    state["status"] = status
    # Baseline cannot be omitted while a candidate remains linked to it.
    state["stages"] = [
        stage
        for stage in state["stages"]
        if stage["name"] != name and not (name == "baseline" and stage["name"] == "candidate")
    ]
    write(root / "status.json", state)
    # Invalid evidence proves neither native aggregation nor the rules scan reads it.
    (root / name / "resolved_run.json").write_text("not json")
    (root / name / "jobs/00000/result.json").write_text("not json")
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    result = offline_report(source)
    assert result["status"] == status
    assert not result["complete"]
    assert name not in result
    assert result["rule_evidence"] == []
    shown = display_report(result, source)
    assert shown["status"] == status
    assert not shown["complete"]
    if name != "baseline":
        assert result["baseline"]["complete"]


@pytest.mark.parametrize("status", ["running", "interrupted", "timeout", "failed"])
@pytest.mark.parametrize("zipped", [False, True])
def test_stopped_outer_ledger_overrides_completed_linked_stages(tmp_path, status, zipped):
    root = tmp_path / "eval"
    evaluation(root, linked=True)
    requested = read(root / "requested_plan.json")
    requested["stage_linkage_version"] = 1
    write(root / "requested_plan.json", requested)
    state = read(root / "status.json")
    state["status"] = status
    write(root / "status.json", state)
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    result = offline_report(source)
    assert result["candidate"]["complete"]
    assert result["status"] == status
    assert not result["complete"]


@pytest.mark.parametrize("zipped", [False, True])
def test_completed_outer_ledger_still_requires_unrecorded_stage_digest(tmp_path, zipped):
    root = tmp_path / "eval"
    evaluation(root, linked=True)
    requested = read(root / "requested_plan.json")
    requested["stage_linkage_version"] = 1
    write(root / "requested_plan.json", requested)
    state = read(root / "status.json")
    state["stages"] = state["stages"][:1]
    write(root / "status.json", state)
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    with pytest.raises(ValueError, match="Missing resolved stage digest for candidate"):
        offline_report(source)
