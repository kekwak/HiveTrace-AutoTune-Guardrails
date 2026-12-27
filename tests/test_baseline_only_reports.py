"""Baseline-only orchestration and offline projections, without model execution."""

from copy import deepcopy
from unittest.mock import patch

import pytest
from test_u1_cli_integration import fake_report, plan, preset
from test_u1_v4_report import Archive

from guardrail_tuner import u1_bridge
from guardrail_tuner.report_view import plan_view, report_summary, report_view
from u1_benchmark import cli_integration
from u1_benchmark.core import read, write
from u1_benchmark.v4_report import build


def archive_plan(tmp_path, *, baseline_only=False):
    archive = Archive(tmp_path / "contract", "baseline" if baseline_only else "search")
    archive.cfg["environment"] = "/missing/environment"
    return {
        "plan_version": 2,
        "status": "no_applicable_rules" if baseline_only else "unverified",
        "config": archive.cfg,
        "rules": {"rules": []},
    }


def empty_plan(adapter="nandi_generation", *, duplicate=False):
    raw = preset("nandi") if adapter == "nandi_generation" else preset("koala")
    proposal = u1_bridge.make_plan(raw, {"rule_features": {}})["rules"]
    # Model a supported adapter with no eligible optimizations while retaining
    # its real capability target and complete declared grid.
    proposal["rules"] = []
    for cell in proposal["applicability"]["cells"].values():
        cell["eligible"] = []
    with patch("u1_benchmark.rule_capabilities.propose", return_value=proposal):
        document = u1_bridge.make_plan(raw, {"rule_features": {}})
    if duplicate:
        document["config"]["candidate"] = deepcopy(document["config"]["baseline"])
        document["config"]["candidate"]["execution"]["rules"] = []
    else:
        document["config"].pop("candidate", None)
        document["config"]["mode"] = "baseline"
    return document


@pytest.mark.parametrize("adapter", ["nandi_generation", "koala"])
@pytest.mark.parametrize("duplicate", [False, True])
def test_auto_baseline_only_validated_plan(tmp_path, adapter, duplicate):
    document = empty_plan(adapter, duplicate=duplicate)
    before = deepcopy(document)
    calls = []
    with patch.object(cli_integration, "report", fake_report):
        result = cli_integration.evaluate(
            document,
            tmp_path / "eval",
            runner=lambda cfg, out: calls.append(deepcopy(cfg)) or {"status": "baseline_complete"},
        )
    assert result["complete"]
    assert [cfg["mode"] for cfg in calls] == ["baseline"]
    assert "candidate" not in calls[0]
    assert document == before
    assert read(tmp_path / "eval/status.json")["baseline_only"] is True
    view = plan_view(document, "plan.json")
    assert view["available_variants"] == ["baseline"]


@pytest.mark.parametrize("change", ["status", "candidate", "declared"])
def test_status_spoof_is_rejected_before_output(tmp_path, change):
    document = empty_plan(duplicate=True)
    if change == "status":
        document = plan()
        document["status"] = "no_applicable_rules"
    elif change == "candidate":
        document["config"]["candidate"]["execution"]["attention"] = "sdpa"
    else:
        document["rules"]["rules"] = ["c12"]
    with pytest.raises(ValueError):
        cli_integration.evaluate(document, tmp_path / "eval", runner=lambda *a: pytest.fail())
    assert not (tmp_path / "eval").exists()


def test_baseline_only_quality_data_has_no_fake_candidate(tmp_path):
    document = empty_plan()
    document["config"].update(
        quality_data={"path": "/private/quality", "manifest_sha256": "a" * 64},
        label_mapping={
            "labels": ["safe", "unsafe"],
            "targets": {"0": "safe", "1": "unsafe"},
            "verdicts": {"SAFE": "safe", "UNSAFE": "unsafe"},
        },
    )
    calls = []
    with patch.object(cli_integration, "report", fake_report):
        cli_integration.evaluate(
            document,
            tmp_path / "eval",
            runner=lambda cfg, out: calls.append(deepcopy(cfg)) or {"status": "baseline_complete"},
        )
    assert [cfg["mode"] for cfg in calls] == ["baseline", "quality"]
    assert all("candidate" not in cfg for cfg in calls)
    assert "data" not in calls[-1]


def test_offline_baseline_aggregation_uses_verified_native_report(tmp_path):
    root = tmp_path / "eval"
    Archive(root / "baseline")
    original = build(root / "baseline", save=False)
    assert original["status"] == "baseline_complete"
    write(
        root / "status.json",
        {
            "status": "completed",
            "baseline_only": True,
            "baseline_reused": False,
            "stages": [{"name": "baseline", "status": "baseline_complete"}],
            "requested_config_sha256": "a" * 64,
        },
    )
    full = cli_integration.report(root, save=False)
    shown = report_summary(report_view(full))
    assert full["complete"] is True
    assert full["status"] == shown["status"] == "baseline_complete"
    assert full["baseline"] == original
    for key, cell in original["cells"].items():
        assert shown["cells"][key]["baseline_p50_ms"] == cell["p50"]["baseline_ms"]
        assert shown["cells"][key]["baseline_p95_ms"] == cell["p95"]["baseline_ms"]
        assert "p95_speedup" not in shown["cells"][key]
        assert "verdicts" not in shown["cells"][key]
        assert "candidate_p95_ms" not in shown["cells"][key]
        assert "baseline" in shown["cells"][key]["resources"]["variants"]
    assert cli_integration.report(root, save=False) == full


def test_v6_coverage_and_oom_reasons_do_not_revise_rejection():
    full = {
        "result_version": 6,
        "status": "rejected",
        "complete": False,
        "coverage": {"declared": 4, "available": 3, "measured": 2},
        "excluded_cells": ["B2/128"],
        "cells": {
            "B1/1": {"status": "reference_pass", "complete": True},
            "B1/128": {"status": "reference_pass", "complete": True},
            "B2/1": {
                "status": "candidate_oom",
                "complete": False,
                "oom_variants": ["candidate"],
                "failures": [
                    {
                        "variant": "candidate",
                        "stage": "latency",
                        "operation": "verify_batch",
                        "worker": "worker-1",
                    }
                ],
            },
            "B2/128": {
                "status": "unsupported_oom",
                "complete": False,
                "oom_variants": ["baseline"],
            },
        },
    }
    before = deepcopy(full)
    shown = report_summary(report_view(full))
    assert shown["status"] == "rejected"
    assert shown["coverage"] == full["coverage"]
    assert shown["passed_cells"] == 2
    assert shown["cells"]["B2/1"]["failures"] == full["cells"]["B2/1"]["failures"]
    assert shown["cells"]["B2/128"]["oom_variants"] == ["baseline"]
    assert full == before


@pytest.mark.parametrize("status", ["baseline_partial_oom", "baseline_unstable", "incomplete"])
def test_baseline_aggregation_preserves_native_status(tmp_path, status):
    write(
        tmp_path / "status.json",
        {
            "status": "completed",
            "baseline_only": True,
            "baseline_reused": False,
            "stages": [],
            "requested_config_sha256": "a" * 64,
        },
    )
    write(tmp_path / "baseline/status.json", {})
    native = {
        "status": status,
        "complete": False,
        "cells": {},
        "result_version": 6,
        "coverage": {"declared": 2, "available": 1, "measured": 1},
        "excluded_cells": ["B1/128"],
    }
    with patch("u1_benchmark.v4_report.build", return_value=native):
        result = cli_integration.report(tmp_path, save=False)
    assert result["status"] == status
    assert result["complete"] is False
    assert result["coverage"] == native["coverage"]


def test_baseline_only_quality_is_single_sided_and_failure_stays_fatal(tmp_path):
    state = {
        "status": "completed",
        "baseline_only": True,
        "baseline_reused": False,
        "stages": [],
        "requested_config_sha256": "a" * 64,
    }
    write(tmp_path / "status.json", state)
    for name in ("baseline", "quality"):
        write(tmp_path / name / "status.json", {})
    baseline = {"status": "baseline_complete", "complete": True, "cells": {}}
    quality = {
        "complete": True,
        "quality": {
            "quality_evaluated": True,
            "quality_by_batch_size": {"1": {"variants": {"baseline": {"status": "passed"}}}},
        },
    }
    with (
        patch(
            "u1_benchmark.v4_report.build",
            side_effect=lambda path, save: baseline if path.name == "baseline" else quality,
        ),
        patch.object(cli_integration, "team_quality", side_effect=AssertionError("No pair exists")),
    ):
        result = cli_integration.report(tmp_path, save=False)
        assert result["quality_evaluated"] is True
        assert "team_quality" not in result
        assert result["status"] == "baseline_complete"
        write(
            tmp_path / "status.json",
            {**state, "status": "timeout", "error_type": "TimeoutError"},
        )
        result = cli_integration.report(tmp_path, save=False)
    assert result["status"] == "timeout"
    assert result["complete"] is False
    assert result["baseline"]["status"] == "baseline_complete"


def test_v6_baseline_summary_has_memory_but_no_comparison():
    full = {
        "mode": "baseline",
        "result_version": 6,
        "status": "baseline_partial_oom",
        "complete": False,
        "coverage": {"declared": 2, "available": 1, "measured": 1},
        "excluded_cells": ["B1/128"],
        "all_cells_faster": False,
        "cells": {
            "B1/1": {
                "status": "baseline_complete",
                "p95": {"baseline_ms": 10},
                "verdicts": {"changed_count": 0},
            },
            "B1/128": {"status": "unsupported_oom", "oom_variants": ["baseline"]},
        },
    }
    shown = report_summary(report_view(full))
    assert shown["status"] == "baseline_partial_oom"
    assert "all_cells_faster" not in shown
    assert shown["cells"]["B1/1"]["baseline_p95_ms"] == 10
    assert "verdicts" not in shown["cells"]["B1/1"]
    assert "candidate_p95_ms" not in shown["cells"]["B1/1"]
    assert shown["cells"]["B1/128"]["oom_variants"] == ["baseline"]


def test_early_candidate_failure_preserves_baseline_command_and_offline_report(
    tmp_path, monkeypatch, capsys
):
    import json

    from guardrail_tuner import cli

    def runner(cfg, directory):
        if cfg["mode"] == "baseline":
            Archive(directory)
            return {"status": "baseline_complete"}
        write(directory / "status.json", {"status": "failed"})
        raise RuntimeError("do not expose private failure text")

    output = tmp_path / "eval"
    result = cli_integration.evaluate(archive_plan(tmp_path), output, runner=runner)
    assert result["candidate"]["environment"] is None
    monkeypatch.setattr(u1_bridge, "evaluate", lambda *args: result)
    monkeypatch.setattr("sys.argv", ["gt", "eval", "--config", "plan", "--output", str(output)])
    assert cli.main() == 1
    live = json.loads(capsys.readouterr().out)
    assert live["launch"]["variant"] == "baseline" and live["gpu"] is None
    assert "private failure text" not in str(live)
    monkeypatch.setattr("sys.argv", ["gt", "report", str(output) + ".zip"])
    assert cli.main() == 0
    offline = json.loads(capsys.readouterr().out)
    assert offline["status"] == live["status"] == "failed"
    assert offline["complete"] is False
    assert build(output / "baseline", save=False)["status"] == "baseline_complete"


def test_archive_failure_is_not_reported_as_success(tmp_path):
    def runner(cfg, directory):
        Archive(directory)
        return {"status": "baseline_complete"}

    output = tmp_path / "run"
    with patch("u1_benchmark.process.archive", side_effect=OSError("disk full")):
        measured = cli_integration.evaluate(
            archive_plan(tmp_path, baseline_only=True), output, runner=runner
        )
    assert measured["status"] == "failed" and not measured["complete"]
    assert measured["baseline"]["status"] == "baseline_complete"
    assert read(output / ".private/evaluated_plan.json")["evaluation"]["status"] == "failed"
    assert measured == read(output / "report.json") == u1_bridge.offline_report(output)
    assert not (tmp_path / "run.zip").exists()


def test_v4_lifecycle_warning_is_derived_without_revising_raw_data():
    raw = {"candidate": {"reference_compatibility": {"lifecycle_differs": True}}}
    original = deepcopy(raw)
    assert "lifecycle" in report_summary(report_view(raw))["warnings"][0]
    assert raw == original


@pytest.mark.parametrize("key", ["data", "quality_data"])
@pytest.mark.parametrize(
    "malformed",
    [
        [{"content": "private"}],
        {"path": ["private"], "manifest_sha256": "a" * 64},
    ],
)
def test_inline_data_cannot_reach_public_plan(tmp_path, key, malformed):
    value = plan()
    value["config"][key] = malformed
    with pytest.raises(ValueError, match="data reference"):
        cli_integration.evaluate(value, tmp_path / "eval", runner=lambda *_: pytest.fail())
    assert not (tmp_path / "eval").exists()
    assert not (tmp_path / "eval.zip").exists()


def test_failed_archive_and_failed_status_write_cannot_restore_success(tmp_path):
    from u1_benchmark import process

    output = tmp_path / "eval"

    def runner(cfg, directory):
        Archive(directory)
        return {"status": "baseline_complete"}

    def fail_after_zip_error(path, obj):
        if obj.get("archive_status") == "failed":
            raise OSError("state persistence unavailable")
        write(path, obj)

    with (
        patch.object(process, "archive", side_effect=OSError("cannot create zip")),
        patch.object(process, "write", fail_after_zip_error),
    ):
        result = cli_integration.evaluate(
            archive_plan(tmp_path, baseline_only=True), output, runner=runner
        )
    assert result["status"] == "failed"
    assert not result["complete"]
    assert result == u1_bridge.offline_report(output)


@pytest.mark.parametrize(
    "field,value",
    [
        ("data", {"path": "local", "manifest_sha256": "private"}),
        ("quality_data", {"path": "local", "manifest_sha256": "g" * 64}),
        ("quality_data", {"path": "local", "manifest_sha256": "b" * 64}),
        ("monitor_validation", {"content": "private"}),
        ("label_mapping", {"annotation": "private"}),
        ("label_mapping", {"labels": "ab", "targets": {"x": "a"}, "verdicts": {"y": "b"}}),
    ],
)
def test_unvalidated_metadata_rejected_before_setup_or_output(tmp_path, field, value):
    doc = plan()
    doc["config"][field] = value
    output = tmp_path / "eval"
    with (
        patch.object(u1_bridge, "read_document", return_value=doc),
        patch("guardrail_tuner.model_env.resolve_environment") as setup,
        pytest.raises(ValueError),
    ):
        u1_bridge.evaluate("plan", str(output), None, setup=True)
    setup.assert_not_called()
    with pytest.raises(ValueError):
        cli_integration.evaluate(doc, output, runner=lambda *_: pytest.fail())
    assert not output.exists()


def test_mapping_keys_are_labels_not_secrets():
    from u1_benchmark.v4_privacy import private_values, public_config

    doc = plan()
    mapping = {
        "labels": ["safe", "unsafe"],
        "targets": {"prompt": "safe", "injection": "unsafe"},
        "verdicts": {"text": "safe", "token": "unsafe"},
    }
    doc["config"].update(
        quality_data={"path": "local", "manifest_sha256": "f" * 64}, label_mapping=mapping
    )
    cfg = u1_bridge.validate_plan(doc)
    public = public_config(cfg)
    assert public["label_mapping"] == mapping
    assert not {"safe", "unsafe"}.intersection(private_values([], cfg))
    assert public_config({"baseline": {"prompt": "private"}})["baseline"]["prompt"] != "private"


def test_nested_archive_failure_overrides_stale_candidate_success(tmp_path):
    from u1_benchmark import process

    root = tmp_path / "eval"
    baseline = Archive(tmp_path / "base")

    def runner(cfg, directory):
        candidate = Archive(directory, "search")
        candidate.reference(baseline)
        success = build(directory, save=False)
        assert success["complete"]
        state = {"status": success["status"]}
        with (
            patch.object(process, "archive", side_effect=OSError("cannot create candidate zip")),
            patch.object(process, "write", side_effect=OSError("cannot persist failure")),
        ):
            process.finish_archive(directory, state, directory / "status.json")
        assert build(directory, save=False)["complete"]
        return state

    result = cli_integration.evaluate(
        archive_plan(tmp_path), root, str(baseline.root), runner=runner
    )
    assert result["status"] == "failed" and not result["complete"]
    assert result["stages"][-1]["archive_status"] == "failed"
    assert read(root / ".private/evaluated_plan.json")["evaluation"]["status"] == "failed"
    assert u1_bridge.offline_report(root)["status"] == "failed"
    assert u1_bridge.offline_report(tmp_path / "eval.zip")["status"] == "failed"


def test_separate_cli_quality_does_not_change_speed_replay(tmp_path):
    from guardrail_tuner.quality import Prediction, QualityRow, evaluate_quality

    root = tmp_path / "eval"
    baseline = Archive(tmp_path / "base")

    def runner(cfg, directory):
        candidate = Archive(directory, "search")
        candidate.reference(baseline)
        return {
            **build(directory, save=False),
            "reference_compatibility": {"status": "compatible"},
        }

    live = cli_integration.evaluate(archive_plan(tmp_path), root, str(baseline.root), runner=runner)
    assert live["complete"]
    assert live["baseline_reused"]
    write(root / "quality/status.json", {"status": "incomplete"})
    assert u1_bridge.offline_report(root) == live
    (root / "quality/status.json").unlink()
    (root / "quality").rmdir()

    def predict(inputs):
        return [Prediction(item.id, "ok", "safe") for item in inputs]

    evaluate_quality(
        [QualityRow("id", "fixture", "safe")],
        predict,
        predict,
        batch_size=1,
        output_dir=root / "quality",
    )
    assert u1_bridge.offline_report(root) == live
    assert u1_bridge.offline_report(tmp_path / "eval.zip") == live
    # A declared native stage with lost evidence must not be mistaken for this CLI add-on.
    state = read(root / "status.json")
    state["stages"].append({"name": "quality", "status": "quality_complete"})
    write(root / "status.json", state)
    assert not u1_bridge.offline_report(root)["complete"]

    # Legacy native evidence can outlive the stage status and schedule entry.
    state["stages"].pop()
    write(root / "status.json", state)
    (root / "quality/status.json").unlink()
    write(root / "quality/resolved_run.json", {"mode": "quality"})
    assert not u1_bridge.offline_report(root)["complete"]
