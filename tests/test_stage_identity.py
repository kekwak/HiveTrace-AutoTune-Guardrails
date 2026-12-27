"""CLI joins authenticate frozen stage relationships without loading models."""

import json
import shutil
import sys
import zlib
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

import pytest
from test_u1_v4_report import Archive

from guardrail_tuner import cli
from guardrail_tuner.u1_bridge import display_report, offline_report
from u1_benchmark import cli_integration, process
from u1_benchmark.core import digest, read, sha, write
from u1_benchmark.v4_evidence import ReferenceMismatch, read_reference
from u1_benchmark.v4_report import build, table


def evaluation(root, *, linked=False, external=False):
    baseline = Archive(root / "baseline")
    candidate = Archive(root / "candidate", "search")
    candidate.reference(baseline)
    config = deepcopy(candidate.cfg)
    stages = [
        {"name": name, "status": "completed"}
        for name in (("candidate",) if external else ("baseline", "candidate"))
    ]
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


def linked_evaluation(root, *, baseline_only=False, external=False, quality=False):
    baseline = Archive(root.parent / "reference" if external else root / "baseline")
    archives = {} if external else {"baseline": baseline}
    if not baseline_only:
        archives["candidate"] = Archive(root / "candidate", "search")
    if quality:
        archives["quality"] = Archive(root / "quality", "quality")
    for archive in (baseline, *(item for item in archives.values() if item is not baseline)):
        archive.resolved["variant_identities"] = {
            side: digest(archive.cfg[side])
            for side in ("baseline", "candidate")
            if side in archive.cfg
        }
        archive.refreeze()
    if "candidate" in archives:
        candidate = archives["candidate"]
        candidate.reference(baseline)
        candidate.resolved["reference_manifest_sha256"] = sha(candidate.root / "reference.json")
        candidate.refreeze()
    config = deepcopy(archives.get("candidate", baseline).cfg)
    config.pop("baseline_ref", None)
    if quality:
        for key in ("quality_data", "quality_batch_sizes", "label_mapping"):
            config[key] = deepcopy(archives["quality"].cfg[key])
    state = {
        "status": "completed",
        "baseline_only": baseline_only,
        "baseline_reused": external,
        "external_baseline_ref": external,
        "stages": [
            {
                "name": name,
                "status": build(archive.root, save=False)["status"],
                "resolved_sha256": sha(archive.root / "resolved_run.json"),
            }
            for name, archive in archives.items()
        ],
        "requested_config_sha256": digest(config),
    }
    write(root / "status.json", state)
    write(
        root / "requested_plan.json",
        {
            "plan_version": 2,
            "stage_linkage_version": 1,
            "config": config,
            "variant_identities": {
                side: digest(config[side]) for side in ("baseline", "candidate") if side in config
            },
        },
    )


@pytest.mark.parametrize("kind", ["comparison", "baseline_only", "external", "quality"])
@pytest.mark.parametrize("zipped", [False, True])
def test_frozen_linked_evaluation_is_complete(tmp_path, kind, zipped):
    root = tmp_path / "eval"
    linked_evaluation(
        root,
        baseline_only=kind == "baseline_only",
        external=kind == "external",
        quality=kind == "quality",
    )
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    result = offline_report(source)
    assert result["complete"]
    assert result.get("baseline_only", False) == (kind == "baseline_only")
    assert result["quality_evaluated"] == (kind == "quality")


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("ledger", [False, True])
@pytest.mark.parametrize("zipped", [False, True])
def test_v010_requested_plan_with_snapshot_identities_is_legacy(tmp_path, external, ledger, zipped):
    root = tmp_path / "eval"
    baseline, candidate = evaluation(root, external=external)
    for archive in (baseline, candidate):
        archive.resolved["variant_identities"] = {
            side: digest(archive.cfg[side])
            for side in ("baseline", "candidate")
            if side in archive.cfg
        }
        archive.refreeze()
    shutil.rmtree(candidate.root / "reference")
    candidate.reference(baseline)
    state = read(root / "status.json")
    if not ledger:
        del state["stages"]
    if external:
        shutil.rmtree(baseline.root)
    write(root / "status.json", state)
    requested = read(root / "requested_plan.json")
    write(root / "requested_plan.json", {**requested, "plan_version": 2})
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    result = offline_report(source)
    assert result["complete"]
    assert result["baseline_reused"] is external


@pytest.mark.parametrize("zipped", [False, True])
def test_linked_comparison_cannot_discard_config_and_candidate(tmp_path, zipped):
    root = tmp_path / "eval"
    linked_evaluation(root)
    requested = read(root / "requested_plan.json")
    del requested["config"]
    write(root / "requested_plan.json", requested)
    state = read(root / "status.json")
    state.update(baseline_only=True, stages=state["stages"][:1])
    write(root / "status.json", state)
    shutil.rmtree(root / "candidate")
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    with pytest.raises(ValueError, match="frozen evaluation config"):
        offline_report(source)


@pytest.mark.parametrize("ledger", [False, True])
@pytest.mark.parametrize("zipped", [False, True])
@pytest.mark.parametrize("damage", ["false_reuse", "lost_baseline"])
def test_legacy_comparison_reuse_matches_local_evidence(tmp_path, ledger, zipped, damage):
    root = tmp_path / "eval"
    evaluation(root)
    state = read(root / "status.json")
    if not ledger:
        del state["stages"]
    if damage == "lost_baseline":
        shutil.rmtree(root / "baseline")
    else:
        state["baseline_reused"] = True
    write(root / "status.json", state)
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    with pytest.raises(ValueError, match="Baseline reuse"):
        offline_report(source)


@pytest.mark.parametrize("ledger", [False, True])
@pytest.mark.parametrize("zipped", [False, True])
def test_completed_legacy_config_cannot_lose_candidate_as_baseline_only(tmp_path, ledger, zipped):
    root = tmp_path / "eval"
    evaluation(root)
    state = read(root / "status.json")
    state["baseline_only"] = True
    if ledger:
        state["stages"] = state["stages"][:1]
    else:
        del state["stages"]
    shutil.rmtree(root / "candidate")
    write(root / "status.json", state)
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    with pytest.raises(ValueError, match="baseline-only flag"):
        offline_report(source)


@pytest.mark.parametrize(
    "evidence,ledger",
    [
        ("requested_identities", "absent"),
        ("requested_identities", "empty"),
        ("requested_identities", "missing_candidate_digest"),
        ("external_flag", "absent"),
        ("external_flag", "empty"),
        ("external_flag", "missing_candidate_digest"),
        ("stage_digest", "missing_candidate_digest"),
    ],
)
@pytest.mark.parametrize("zipped", [False, True])
def test_modern_completed_archive_requires_linkage_without_marker(
    tmp_path, evidence, ledger, zipped
):
    root = tmp_path / "eval"
    linked_evaluation(root)
    requested = read(root / "requested_plan.json")
    del requested["stage_linkage_version"]
    state = read(root / "status.json")
    if evidence != "requested_identities":
        del requested["variant_identities"]
        del requested["plan_version"]
    if evidence != "external_flag":
        del state["external_baseline_ref"]
    if ledger == "absent":
        del state["stages"]
    elif ledger == "empty":
        state["stages"] = []
    else:
        del state["stages"][1]["resolved_sha256"]
    write(root / "requested_plan.json", requested)
    write(root / "status.json", state)
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    with pytest.raises(ValueError, match="stage (ledger|digest)"):
        offline_report(source)


@pytest.mark.parametrize("modern", [False, True])
@pytest.mark.parametrize("zipped", [False, True])
def test_real_v62_snapshot_does_not_alone_imply_cli_linkage(tmp_path, modern, zipped):
    from test_archive_compatibility import baseline

    root = tmp_path / "eval"
    archive = baseline(root / "baseline", 6)
    archive.resolved.update(
        acceptance_version=2,
        variant_identities={"baseline": digest(archive.cfg["baseline"])},
    )
    archive.refreeze()
    native = build(archive.root, save=False)
    assert native["complete"]
    assert native["result_version"] == 6 and native["acceptance_version"] == 2
    write(
        root / "status.json",
        {
            "status": "completed",
            "baseline_only": True,
            "baseline_reused": False,
            "requested_config_sha256": digest(archive.cfg),
        },
    )
    requested = {"plan_version": 2, "config": archive.cfg}
    if modern:
        requested["variant_identities"] = archive.resolved["variant_identities"]
    write(root / "requested_plan.json", requested)
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    if modern:
        with pytest.raises(ValueError, match="stage ledger"):
            offline_report(source)
    else:
        assert offline_report(source)["complete"]


@pytest.mark.parametrize(
    "damage", ["local_reused", "local_external", "external_not_reused", "baseline_only_reused"]
)
@pytest.mark.parametrize("zipped", [False, True])
def test_completed_baseline_reuse_flags_must_be_consistent(tmp_path, damage, zipped):
    root = tmp_path / "eval"
    linked_evaluation(
        root,
        baseline_only=damage == "baseline_only_reused",
        external=damage == "external_not_reused",
    )
    state = read(root / "status.json")
    if damage == "local_external":
        state["external_baseline_ref"] = True
        shutil.rmtree(root / "baseline")
    else:
        state["baseline_reused"] = damage != "external_not_reused"
    write(root / "status.json", state)
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    with pytest.raises(ValueError, match="[Bb]aseline.*reuse"):
        offline_report(source)


@pytest.mark.parametrize("name", ["baseline", "candidate", "quality"])
@pytest.mark.parametrize("filename", ["status.json", "archive_status.json"])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("zipped", [False, True])
def test_completed_stage_own_archive_failure_cannot_be_hidden(
    tmp_path, name, filename, legacy, zipped
):
    root = tmp_path / "eval"
    if legacy:
        evaluation(root)
        quality = Archive(root / "quality", "quality")
        requested = read(root / "requested_plan.json")
        for key in ("quality_data", "quality_batch_sizes", "label_mapping"):
            requested["config"][key] = deepcopy(quality.cfg[key])
        write(root / "requested_plan.json", requested)
        state = read(root / "status.json")
        del state["stages"]
        write(root / "status.json", state)
    else:
        linked_evaluation(root, quality=True)
    assert offline_report(root)["complete"]
    path = root / name / filename
    saved = read(path) if path.is_file() else {}
    write(path, {**saved, "archive_status": "failed"})
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    with pytest.raises(ValueError, match="Failed stage archive"):
        offline_report(source)


@pytest.mark.parametrize("name", ["baseline", "candidate", "quality"])
@pytest.mark.parametrize("missing_status", [False, True])
def test_production_archive_keeps_failed_stage_sidecar_without_optional_budget(
    tmp_path, name, missing_status
):
    root = tmp_path / "eval"
    linked_evaluation(root, quality=True)
    write(root / name / "archive_status.json", {"archive_status": "failed"})
    if missing_status:
        (root / name / "status.json").unlink()
    with patch.object(process, "OPTIONAL_ARCHIVE_LIMIT", 0):
        source = process.archive(root)
    with ZipFile(source) as archive:
        assert f"{name}/archive_status.json" in archive.namelist()
    for source in (root, source):
        with pytest.raises(ValueError, match="Failed stage archive"):
            offline_report(source)


@pytest.mark.parametrize("baseline_only", [False, True])
@pytest.mark.parametrize("remove_candidate", [False, True])
@pytest.mark.parametrize("zipped", [False, True])
def test_completed_baseline_only_flag_must_match_frozen_config(
    tmp_path, baseline_only, remove_candidate, zipped
):
    root = tmp_path / "eval"
    linked_evaluation(root, baseline_only=baseline_only)
    assert offline_report(root)["complete"]
    state = read(root / "status.json")
    state["baseline_only"] = not baseline_only
    if remove_candidate and not baseline_only:
        state["stages"] = state["stages"][:1]
        shutil.rmtree(root / "candidate")
    write(root / "status.json", state)
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    with pytest.raises(ValueError, match="baseline-only flag"):
        offline_report(source)


@pytest.mark.parametrize("baseline_only", [False, True])
@pytest.mark.parametrize("damage", ["baseline", "candidate", "empty", "null", "absent"])
@pytest.mark.parametrize("zipped", [False, True])
def test_completed_variant_identity_membership_must_match_frozen_config(
    tmp_path, baseline_only, damage, zipped
):
    root = tmp_path / "eval"
    linked_evaluation(root, baseline_only=baseline_only)
    assert offline_report(root)["complete"]
    requested = read(root / "requested_plan.json")
    identities = requested["variant_identities"]
    if damage == "absent":
        del requested["variant_identities"]
    elif damage == "baseline":
        del identities["baseline"]
    elif damage == "candidate":
        if baseline_only:
            identities["candidate"] = "f" * 64
        else:
            del identities["candidate"]
    else:
        requested["variant_identities"] = {} if damage == "empty" else None
    write(root / "requested_plan.json", requested)
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    with pytest.raises(ValueError, match="Requested variant identities"):
        offline_report(source)


@pytest.mark.parametrize("parent", ["", "candidate"])
@pytest.mark.parametrize("zipped", [False, True])
def test_archive_receipt_requires_unambiguous_status(tmp_path, parent, zipped):
    root = tmp_path / "eval"
    linked_evaluation(root, external=True)
    receipt = root / parent / "archive_status.json"

    def replay():
        source = shutil.make_archive(str(root), "zip", root) if zipped else root
        return offline_report(source)

    write(receipt, {"archive_status": "created"})
    assert replay()["complete"]
    for malformed in (
        "null",
        "[]",
        "{}",
        '{"archive_status":"unknown"}',
        '{"archive_status":"failed","archive_status":"created"}',
    ):
        receipt.write_text(malformed)
        with pytest.raises(ValueError, match="invalid_archive_receipt"):
            replay()


@pytest.mark.parametrize("zipped", [False, True])
def test_standalone_baseline_receipts_agree_with_reference_and_report(tmp_path, zipped):
    root = tmp_path / "run"
    linked_evaluation(root, baseline_only=True)
    base = root / "baseline"
    state = {**read(base / "status.json"), "status": "baseline_complete"}
    write(base / "status.json", state)
    build(base)

    def source():
        return shutil.make_archive(str(base), "zip", base) if zipped else base

    receipt = base / "archive_status.json"
    for legacy in (True, False):
        if not legacy:
            write(receipt, {"archive_status": "created"})
        path = source()
        assert offline_report(path)["complete"]
        assert read_reference(path)["excluded_cells"] == []

    for damaged in (
        None,
        '{"archive_status":"failed"}',
        '{"archive_status":"failed","archive_status":"created"}',
        "null",
        "{}",
        "{",
    ):
        if damaged is None:
            write(base / "status.json", {**state, "archive_status": "failed"})
        else:
            write(base / "status.json", state)
            receipt.write_text(damaged)
        path = source()
        assert not build(path, save=False)["complete"]
        with pytest.raises(ValueError, match="Invalid archive receipt"):
            offline_report(path)
        with pytest.raises(ReferenceMismatch):
            read_reference(path)


@pytest.mark.parametrize("status", ["rejected", "partial", "incomplete"])
@pytest.mark.parametrize("zipped", [False, True])
def test_standalone_report_cannot_promote_failed_baseline(
    tmp_path, monkeypatch, capsys, status, zipped
):
    base = tmp_path / "baseline"
    archive = Archive(base)
    build(base)
    assert offline_report(base)["status"] == "baseline_complete"
    write(base / "status.json", {**archive.state, "status": status})
    source = Path(shutil.make_archive(str(base), "zip", base)) if zipped else base
    report = build(source, save=False)
    assert not report["complete"]
    assert "terminal_status_mismatch" in report["errors"]
    assert table([source], tmp_path / "table.json")["rows"] == 0
    assert_invalid_archive(source, monkeypatch, capsys)
    with pytest.raises(ReferenceMismatch):
        read_reference(source)


def test_legacy_eval_without_stage_records_checks_native_status(tmp_path):
    root = tmp_path / "eval"
    evaluation(root)
    state = read(root / "status.json")
    del state["stages"]
    write(root / "status.json", state)
    assert offline_report(root)["complete"]
    path = root / "candidate/status.json"
    write(path, {**read(path), "status": "rejected"})
    with pytest.raises(ValueError, match="Stage status differs"):
        offline_report(root)


@pytest.mark.parametrize("status", ["partial", "incomplete"])
def test_failed_packaging_preserves_partial_diagnostics(tmp_path, status):
    root = tmp_path / "baseline"
    archive = Archive(root)
    write(root / "status.json", {**archive.state, "status": status})
    write(root / "archive_status.json", {"archive_status": "failed"})
    report = offline_report(root)
    assert not report["complete"]
    assert report["cells"]
    assert "partial_run_archive_failed" in report["errors"]
    assert report["status"] in ("partial", "incomplete")


def test_non_file_receipts_are_not_missing_legacy_receipts(tmp_path):
    root = tmp_path / "baseline"
    archive = Archive(root)
    write(root / "status.json", {**archive.state, "status": "baseline_complete"})
    build(root)
    receipt = root / "archive_status.json"
    receipt.symlink_to(root / "missing.json")
    with pytest.raises(ValueError, match="Invalid archive receipt"):
        offline_report(root)
    with pytest.raises(ReferenceMismatch):
        read_reference(root)
    receipt.unlink()
    receipt.mkdir()
    zipped = shutil.make_archive(str(root), "zip", root)
    with pytest.raises(ValueError, match="Invalid archive receipt"):
        offline_report(zipped)
    with pytest.raises(ReferenceMismatch):
        read_reference(zipped)


@pytest.mark.parametrize(
    "receipt", ["null", '{"archive_status":"failed","archive_status":"created"}']
)
@pytest.mark.parametrize("standalone", [False, True])
def test_invalid_receipt_cli_reports_archive_error(
    tmp_path, monkeypatch, capsys, receipt, standalone
):
    root = tmp_path / "eval"
    linked_evaluation(root, baseline_only=standalone, external=not standalone)
    if standalone:
        root = root / "baseline"
    (root / "archive_status.json").write_text(receipt)
    assert_invalid_archive(root, monkeypatch, capsys)


@pytest.mark.parametrize(
    "filename,field",
    [
        ("requested_plan.json", "config"),
        ("requested_plan.json", "config.candidate.execution"),
        ("requested_plan.json", "config.data"),
        ("candidate/resolved_run.json", "config"),
        ("candidate/resolved_run.json", "variant_identities"),
        ("candidate/reference.json", "files"),
    ],
)
def test_malformed_snapshot_cli_reports_archive_error(
    tmp_path, monkeypatch, capsys, filename, field
):
    root = tmp_path / "eval"
    linked_evaluation(root)
    path = root / filename
    document = current = read(path)
    *parents, key = field.split(".")
    for parent in parents:
        current = current[parent]
    current[key] = None
    write(path, document)
    with pytest.raises(ValueError):
        offline_report(root)
    assert_invalid_archive(root, monkeypatch, capsys)


@pytest.mark.parametrize("damage", ["truncated", "bad_crc", "bad_deflate"])
def test_corrupted_zip_cli_reports_archive_error(tmp_path, monkeypatch, capsys, damage):
    root = tmp_path / "eval"
    linked_evaluation(root)
    source = tmp_path / "eval.zip"
    compression = ZIP_DEFLATED if damage == "bad_deflate" else ZIP_STORED
    with ZipFile(source, "w", compression=compression) as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                archive.writestr(path.relative_to(root).as_posix(), path.read_bytes())
        member = archive.getinfo("requested_plan.json")
        data_offset = member.header_offset + len(member.FileHeader())
    assert offline_report(source)["complete"]

    contents = bytearray(source.read_bytes())
    if damage == "truncated":
        del contents[-22:]
    elif damage == "bad_deflate":
        contents[data_offset] |= 0b110  # Reserved DEFLATE block type, before CRC validation.
    else:
        contents[data_offset] ^= 1
    source.write_bytes(contents)
    with pytest.raises(zlib.error if damage == "bad_deflate" else BadZipFile):
        offline_report(source)
    assert_invalid_archive(source, monkeypatch, capsys)


@pytest.mark.parametrize("standalone", [False, True])
@pytest.mark.parametrize("zipped", [False, True])
@pytest.mark.parametrize("status", [None, "null", "{}", '{"status":" "}', '{"status":123}'])
def test_invalid_root_status_is_an_archive_error(
    tmp_path, monkeypatch, capsys, standalone, zipped, status
):
    root = tmp_path / "eval"
    linked_evaluation(root, baseline_only=True)
    if standalone:
        root = root / "baseline"
    if status is None:
        (root / "status.json").unlink()
    else:
        (root / "status.json").write_text(status)
    if zipped:
        root = Path(shutil.make_archive(str(root), "zip", root))
    assert_invalid_archive(root, monkeypatch, capsys)


@pytest.mark.parametrize("zipped", [False, True])
@pytest.mark.parametrize("damage", ["no_plan", "no_snapshot", "null_baseline", "null_config"])
def test_report_rejects_damaged_root_snapshot(tmp_path, monkeypatch, capsys, zipped, damage):
    root = tmp_path / "eval"
    linked_evaluation(root, baseline_only=True)
    if damage == "no_plan":
        (root / "requested_plan.json").unlink()
    else:
        root = root / "baseline"
        path = root / "resolved_run.json"
        if damage == "no_snapshot":
            path.unlink()
        else:
            snapshot = read(path)
            if damage == "null_baseline":
                snapshot["config"]["baseline"] = None
            else:
                snapshot["config"] = None
            write(path, snapshot)
    if zipped:
        root = Path(shutil.make_archive(str(root), "zip", root))
    for debug in (False, True):
        assert_invalid_archive(root, monkeypatch, capsys, debug=debug)


def assert_invalid_archive(root, monkeypatch, capsys, *, debug=False):
    monkeypatch.setenv("XDG_STATE_HOME", str(root.parent))
    args = ["gt", "report", str(root)]
    if debug:
        args.append("--debug")
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    failure = json.loads(captured.out)
    assert (failure["phase"], failure["code"]) == ("report", "invalid_archive")
    assert "archive" in failure["action"]
    assert "baseline" not in failure["action"]


@pytest.mark.parametrize("stages", [None, [None], [[]], [{}]])
def test_invalid_ledger_shape_is_a_structured_report_error(tmp_path, stages):
    write(tmp_path / "status.json", {"status": "completed", "stages": stages})
    with pytest.raises(ValueError, match="stage ledger"):
        cli_integration.report(tmp_path, save=False)


@pytest.mark.parametrize("sidecar", [False, True])
@pytest.mark.parametrize("zipped", [False, True])
def test_completed_evaluation_rejects_failed_outer_archive(tmp_path, sidecar, zipped):
    root = tmp_path / "eval"
    linked_evaluation(root)
    if sidecar:
        write(root / "archive_status.json", {"archive_status": "failed"})
    else:
        state = read(root / "status.json")
        write(root / "status.json", {**state, "archive_status": "failed"})
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    with pytest.raises(ValueError, match="Failed outer archive"):
        offline_report(source)


@pytest.mark.parametrize("name", ["baseline", "candidate", "quality"])
@pytest.mark.parametrize("transport_status", [False, True])
@pytest.mark.parametrize("zipped", [False, True])
def test_completed_evaluation_rejects_failed_stage_archive(
    tmp_path, name, transport_status, zipped
):
    root = tmp_path / "eval"
    linked_evaluation(root, quality=True)
    assert offline_report(root)["complete"]
    state = read(root / "status.json")
    record = next(stage for stage in state["stages"] if stage["name"] == name)
    record["archive_status"] = "failed"
    if transport_status:
        record["status"] = "completed"
    write(root / "status.json", state)
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    with pytest.raises(ValueError, match="Failed stage archive"):
        offline_report(source)


@pytest.mark.parametrize("status", ["running", "interrupted", "timeout", "failed"])
@pytest.mark.parametrize("zipped", [False, True])
def test_stopped_evaluation_preserves_failed_stage_archive(tmp_path, status, zipped):
    root = tmp_path / "eval"
    linked_evaluation(root)
    state = read(root / "status.json")
    state["status"] = status
    state["stages"][-1]["archive_status"] = "failed"
    write(root / "status.json", state)
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    result = offline_report(source)
    assert result["status"] == status
    assert not result["complete"]
    assert result["candidate"]["complete"]


@pytest.mark.parametrize(
    "damage",
    [
        "external_baseline",
        "unexpected_quality",
        "missing_baseline",
        "missing_baseline_snapshot",
        "missing_baseline_marker",
    ],
)
@pytest.mark.parametrize("zipped", [False, True])
def test_completed_stages_must_follow_requested_config(tmp_path, damage, zipped):
    root = tmp_path / "eval"
    linked_evaluation(
        root, baseline_only=damage == "external_baseline", quality=damage == "unexpected_quality"
    )
    assert offline_report(root)["complete"]
    state = read(root / "status.json")
    if damage == "external_baseline":
        state["external_baseline_ref"] = True
        message = "cannot use an external baseline reference"
    elif damage == "unexpected_quality":
        requested = read(root / "requested_plan.json")
        del requested["config"]["quality_data"]
        write(root / "requested_plan.json", requested)
        message = "Unexpected evaluation stages"
    elif damage == "missing_baseline":
        state["stages"] = state["stages"][1:]
        shutil.rmtree(root / "baseline")
        message = "Missing resolved stage digest for baseline"
    else:
        if damage == "missing_baseline_marker":
            del state["external_baseline_ref"]
        shutil.rmtree(root / "baseline")
        message = "Missing measured local baseline"
    write(root / "status.json", state)
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    with pytest.raises(ValueError, match=message):
        offline_report(source)


@pytest.mark.parametrize("remove", ["ledger", "directory", "status"])
@pytest.mark.parametrize("zipped", [False, True])
def test_frozen_linked_quality_cannot_be_silently_omitted(tmp_path, remove, zipped):
    root = tmp_path / "eval"
    linked_evaluation(root, quality=True)
    assert offline_report(root)["complete"]
    if remove == "ledger":
        state = read(root / "status.json")
        state["stages"] = state["stages"][:-1]
        write(root / "status.json", state)
        shutil.rmtree(root / "quality")
    elif remove == "directory":
        shutil.rmtree(root / "quality")
    else:
        (root / "quality/status.json").unlink()
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    if remove == "ledger":
        with pytest.raises(ValueError, match="Missing resolved stage digest for quality"):
            offline_report(source)
    else:
        result = offline_report(source)
        assert result["status"] == "incomplete"
        assert not result["complete"]


@pytest.mark.parametrize("status", ["incomplete", "unknown"])
def test_unknown_outer_status_cannot_be_upgraded_by_candidate(tmp_path, status):
    root = tmp_path / "eval"
    evaluation(root, linked=True)
    state = read(root / "status.json")
    write(root / "status.json", {**state, "status": status})
    with pytest.raises(ValueError, match="evaluation status"):
        offline_report(root)


@pytest.mark.parametrize(
    "field", ["mode", "baseline", "data", "batch_sizes_by_bucket", "comparison"]
)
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
    elif field == "comparison":
        requested["config"]["comparison"] = "parameter"
    else:
        requested["config"][field] = {"custom": [1]}
    write(root / "requested_plan.json", requested)
    with pytest.raises(ValueError):
        cli_integration.report(root, save=False)


@pytest.mark.parametrize("damage", ["status", "duplicate", "contradiction"])
@pytest.mark.parametrize("zipped", [False, True])
def test_completed_stage_ledger_must_match_files(tmp_path, damage, zipped):
    root = tmp_path / "eval"
    evaluation(root, linked=True)
    requested = read(root / "requested_plan.json")
    requested["stage_linkage_version"] = 1
    write(root / "requested_plan.json", requested)
    assert offline_report(root)["complete"]
    state = read(root / "status.json")
    if damage == "status":
        (root / "candidate/status.json").unlink()
    elif damage == "duplicate":
        state["stages"].append(state["stages"][1])
    else:
        state["stages"][1]["status"] = "failed"
    write(root / "status.json", state)
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    if damage == "status":
        result = offline_report(source)
        assert not result["complete"] and result["status"] == "incomplete"
    else:
        with pytest.raises(ValueError, match="stage"):
            offline_report(source)


def test_only_legacy_archives_can_omit_the_stage_ledger(tmp_path):
    root = tmp_path / "eval"
    evaluation(root)
    state = read(root / "status.json")
    del state["stages"]
    write(root / "status.json", state)
    assert offline_report(root)["complete"]
    requested = read(root / "requested_plan.json")
    write(root / "requested_plan.json", {**requested, "stage_linkage_version": 1})
    with pytest.raises(ValueError, match="stage ledger"):
        offline_report(root)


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


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("zipped", [False, True])
def test_rule_evidence_comes_only_from_replayed_workers(tmp_path, linked, zipped):
    root = tmp_path / "eval"
    _, candidate = evaluation(root, linked=linked, external=True)
    shutil.rmtree(root / "baseline")
    worker = candidate.worker("preflight", variant="candidate")
    candidate.mutate(
        worker,
        lambda value: value.update(
            backend_proof={"team_rules": {"applied": ["u4"], "debug": "not public"}}
        ),
    )
    candidate.refreeze()  # Legacy latency jobs reference the proof but omit its copy.
    original = offline_report(root)
    assert original["complete"]
    assert original["rule_evidence"] == [
        {
            "stage": "preflight",
            "variant": "candidate",
            "bucket": "custom",
            "batch_size": 4,
            "applied": ["u4"],
        }
    ]
    # A copied baseline is not a stage of this external-reference evaluation.
    stale = root / ("baseline" if linked else "unrelated") / "jobs/00000"
    write(stale / "job.json", {"stage": "preflight", "variant": "baseline", "bucket": "B99"})
    write(stale / "result.json", {"backend_proof": {"team_rules": {"applied": ["u1"]}}})
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    assert offline_report(source) == original

    (stale / "result.json").write_text("invalid stale JSON")
    source = shutil.make_archive(str(root), "zip", root) if zipped else root
    replayed = offline_report(source)
    assert replayed == original
    assert display_report(replayed, source)["complete"]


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
    state["stages"][0]["resolved_sha256"] = sha(candidate.root / "resolved_run.json")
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
    assert not result["all_cells_faster"]
    assert not display_report(result, source)["all_cells_faster"]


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
