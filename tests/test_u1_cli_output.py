"""Production CLI projections and observation, without model weights or GPU."""

import io
import json
import stat
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import pytest

from guardrail_tuner import cli, u1_bridge
from guardrail_tuner.jsonl_process import PersistentJSONLRunner
from guardrail_tuner.report_view import (
    plan_view,
    report_summary,
    report_view,
    resources,
    rules_view,
)
from u1_benchmark import cli_events

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "results/u1_handoff/2026-11-26-cli-eval"


@pytest.mark.parametrize("debug", [False, True])
def test_plan_view_keeps_saved_execution_document(monkeypatch, tmp_path, capsys, debug):
    full = {
        "plan_version": 2,
        "status": "unverified",
        "config": {
            "baseline": {
                "weights": {"repo": "test/model", "revision": "fixed"},
                "adapter": "hf_sequence_classification",
                "execution": {"runtime": "eager", "dtype": "float32"},
            },
            "candidate": {"execution": {"rules": ["u4", "u1"]}},
            "data": {"path": "PRIVATE"},
            "mode": "search",
            "batch_sizes_by_bucket": {"B1": [1, 256]},
        },
        "rules": {"rules": ["u4", "u1"], "skipped": {}},
    }
    before = deepcopy(full)
    source, output = tmp_path / "base.json", tmp_path / "plan.json"
    source.write_text(json.dumps(full["config"]))
    monkeypatch.setattr(cli, "inspect_model", lambda *args: {})
    monkeypatch.setattr(u1_bridge, "make_plan", lambda *args: full)
    monkeypatch.setattr(
        sys,
        "argv",
        ["gt", "plan", "--config", str(source), "--output", str(output)]
        + (["--debug"] if debug else []),
    )
    assert cli.main() == 0
    shown = json.loads(capsys.readouterr().out)
    assert json.loads(output.read_text()) == before == full
    if debug:
        assert shown == full
    else:
        assert "PRIVATE" not in json.dumps(shown)
        assert "config" not in shown
        assert shown["proposed_optimizations"][0]["name"] == "torch.compile"
        assert shown["measurement"]["batch_sizes_by_bucket"] == {"B1": [1, 256]}
        assert shown["plan_file"] == str(output)
        assert shown["status"] == "unverified"


def test_plan_view_missing_contract_and_no_output():
    shown = plan_view({"status": "needs_inference_contract", "missing": ["contract"]}, None)
    assert shown["missing"] == ["contract"]
    assert shown["proposed_optimizations"] == []
    assert shown["plan_file"] is None


@pytest.mark.parametrize("name", ["protectai", "accuknox-repeat"])
def test_saved_report_projection_preserves_numbers(name):
    full = json.loads((EVIDENCE / f"{name}-validation.report.json").read_text())
    before = deepcopy(full)
    view = report_view(full)
    assert full == before
    assert view["status"] == full["status"]
    assert view["environment"]["gpu"] == "NVIDIA GeForce RTX 5090"
    for key, cell in full["cells"].items():
        public = view["cells"][key]
        for field in ("p50", "p95", "throughput", "reasons", "status"):
            assert public[field] == cell[field]
        assert public["p95_speedup"] == 1 / cell["p95"]["ratio"]
        assert public["verdicts"]["n"] == 400
        assert public["verdicts"]["unstable_count"] == 0
    text = json.dumps(view)
    for field in (
        "worker_evidence",
        "series_evidence",
        "reference_diagnostics",
        "changed_ids",
        "unstable_ids",
        "lifecycle_id",
        "packages",
        "source_inventory_sha256",
    ):
        assert field not in text


@pytest.mark.parametrize("name", ["protectai", "accuknox-repeat"])
def test_default_summary_preserves_results_and_is_short(name):
    full = json.loads((EVIDENCE / f"{name}-validation.report.json").read_text())
    before = deepcopy(full)
    summary = report_summary(report_view(full))
    assert full == before
    assert summary["view_version"] == 2
    assert summary["status"] == full["status"]
    for key, cell in full["cells"].items():
        shown = summary["cells"][key]
        for quantile in ("p50", "p95"):
            for side in ("baseline", "candidate"):
                assert shown[f"{side}_{quantile}_ms"] == cell[quantile][f"{side}_ms"]
        assert shown["reasons"] == cell["reasons"]
        assert shown["verdicts"]["n"] == 400
        assert shown["verdicts"]["changed_count"] == cell["verdicts"]["changed_count"]
    rendered = json.dumps(summary, indent=2)
    assert "resources" not in rendered
    assert len(rendered.splitlines()) < 30 + 26 * len(full["cells"])


@pytest.mark.parametrize("ratio", [0, -1, None, "2", True, float("inf"), float("nan")])
def test_unavailable_speedup_is_json_null(ratio):
    view = report_view({"cells": {"B1/1": {"p95": {"ratio": ratio}}}})
    assert view["cells"]["B1/1"]["p95_speedup"] is None
    json.dumps(view, allow_nan=False)


@pytest.mark.parametrize(
    "status",
    [
        "reference_pass",
        "below_target",
        "inconclusive",
        "incomplete",
        "baseline_complete",
        "quality_complete",
        "failed",
    ],
)
def test_view_does_not_invent_acceptance_or_candidate(status):
    result = report_view({"status": status, "complete": False, "cells": {}})
    assert result["status"] == status
    assert result["complete"] is False
    assert "candidate" not in result
    assert "comparison_design" not in result


def test_rules_deduplicate_but_do_not_union_divergent_proofs():
    common = {"variant": "candidate", "bucket": "B1", "batch_size": 256}
    first = {
        **common,
        "requested": ["c7", "u1"],
        "already_active": ["c7"],
        "applied": [],
        "skipped": {"u1": "batch_size"},
    }
    assert rules_view([first, {**first, "stage": "latency"}])[0]["already_active"] == ["c7"]
    divergent = rules_view([first, {**first, "applied": ["u1"], "skipped": {}}])[0]
    assert divergent["status"] == "divergent"
    assert "applied" not in divergent


def test_resources_keep_units_partial_and_maximum_not_sum():
    row = {
        "variant": "baseline",
        "memory": {"sampler": {"setup": {"status": "measured", "sampled_gpu_peak_mib": 12}}},
        "preparation": {"setup_seconds": {"status": "measured", "value": 3}},
    }
    result = resources([row, row, {"variant": "baseline"}])["variants"]["baseline"]
    assert result["memory"]["setup"]["process_peak_mib"] == {"status": "partial", "value": 12}
    assert result["memory"]["inference"]["allocated_bytes"]["value"] is None
    assert result["maximum_stage_seconds"]["setup_seconds"]["value"] == 3


def test_quality_coverage_denominator_and_slices_without_predictions():
    metric = {
        "status": "evaluated",
        "overall": {"total": 10, "evaluated": 8, "coverage": 0.8, "accuracy": 0.75},
        "slices": {"language": {"RU": {"total": 3}}},
        "predictions": ["PRIVATE"],
    }
    quality = {
        "quality_status": "partial_coverage",
        "quality_evaluated": True,
        "quality_by_batch_size": {
            "16": {
                "variants": {"baseline": {"quality": metric}},
                "baseline_to_candidate": {
                    "n": 7,
                    "total": 10,
                    "coverage": 0.7,
                    "changed_count": 1,
                    "changed_ids": ["PRIVATE"],
                    "unstable_ids": [],
                },
            }
        },
    }
    result = report_view({"quality": quality})["quality"]
    cell = result["quality_by_batch_size"]["16"]
    assert cell["baseline_to_candidate"]["n"] == 7
    assert cell["variants"]["baseline"]["quality"]["overall"]["coverage"] == 0.8
    assert "PRIVATE" not in json.dumps(result)


@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("quiet", [False, True])
def test_cli_eval_progress_stdout_debug_and_quiet(monkeypatch, tmp_path, capsys, debug, quiet):
    full = {"status": "below_target", "complete": True, "worker_evidence": ["technical"]}

    def evaluate(*args, **kwargs):
        cli_events.stage("load", variant="candidate", bucket="B1", batch_size=16)
        cli_events.stage("warmup")
        return deepcopy(full)

    monkeypatch.setattr(u1_bridge, "evaluate", evaluate)
    monkeypatch.setattr(
        sys,
        "argv",
        ["guardrail-tuner", "eval", "--config", "plan.json", "--output", str(tmp_path / "run")]
        + (["--debug"] if debug else [])
        + (["--quiet"] if quiet else []),
    )
    assert cli.main() == 0
    output = capsys.readouterr()
    shown = json.loads(output.out)
    assert (shown == full) if debug else shown["view_version"] == 2
    assert bool(output.err) is (not quiet)
    assert full["worker_evidence"] == ["technical"]


def test_observer_corrupt_event_and_write_failure_are_not_measurement_errors(tmp_path, capsys):
    with cli_events.Observation() as observation:
        with observation.path.open("a") as stream:
            stream.write("PRIVATE-not-json\n")
        cli_events.stage("report")
    output = capsys.readouterr()
    assert "PRIVATE" not in output.err
    assert output.err.count("observation unavailable") == 1
    assert "report" in output.err
    assert observation.errors == []


def test_safe_exception_diagnostic_permissions_and_no_messages(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    try:
        raise ValueError("HF_TOKEN=PRIVATE-TOKEN\nPRIVATE-INPUT")
    except ValueError as error:
        record = cli_events.error_record(error, phase="load")
    path = Path(cli_events.persist(record))
    assert "PRIVATE" not in path.read_text()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert record["code"] == "runtime_failure"


def test_diagnostic_write_failure_preserves_primary(monkeypatch, tmp_path, capsys):
    bad = tmp_path / "file"
    bad.write_text("occupied")
    monkeypatch.setenv("XDG_STATE_HOME", str(bad))
    record = cli_events.error_record(TimeoutError("PRIVATE"))
    assert cli_events.persist(record) is None
    assert record["code"] == "timeout"
    assert "PRIVATE" not in capsys.readouterr().err


def test_subprocess_drain_is_bounded_and_raw_stderr_is_not_diagnostic():
    records = []
    code = (
        "import sys,json; sys.stderr.write('PRIVATE'*100000+'\\n'); "
        "sys.stderr.write('U1_DIAGNOSTIC '+json.dumps({'kind':'error','phase':'load',"
        "'error_type':'RuntimeError','code':'runtime_failure','message':'PRIVATE'})+'\\n'); "
        "sys.stderr.flush(); input(); print('{}',flush=True)"
    )
    with PersistentJSONLRunner(
        [sys.executable, "-c", code],
        10,
        diagnostic_sink=lambda r: records.append(cli_events.sanitize(r)),
    ) as runner:
        assert runner.run({}) == {}
    assert len(records) == 1
    assert "PRIVATE" not in json.dumps(records)


@pytest.mark.parametrize(
    "code,expected",
    [
        ("import time; time.sleep(10)", "timeout"),
        ("input(); print('bad',flush=True)", "worker_response"),
    ],
)
def test_transport_failure_is_structured(code, expected):
    records = []
    with PersistentJSONLRunner(
        [sys.executable, "-c", code], 0.1, diagnostic_sink=records.append
    ) as runner:
        with pytest.raises(ValueError):
            runner.run({})
    assert records[-1]["code"] == expected


def test_worker_failure_has_no_private_exception_in_output(monkeypatch):
    from u1_benchmark import cli_integration, v4_evidence

    monkeypatch.setattr(
        v4_evidence, "configure_gpu", lambda _: (_ for _ in ()).throw(RuntimeError("PRIVATE"))
    )
    output = io.StringIO()
    cli_integration.infer_session(
        {"environment": "fake"}, io.StringIO('{"operation":"load"}\n'), output, "unused"
    )
    result = json.loads(output.getvalue())
    assert result["diagnostic"]["phase"] == "load"
    assert "PRIVATE" not in output.getvalue()


def test_archive_view_keeps_original_source_not_extraction_directory(tmp_path):
    source = tmp_path / "eval.zip"
    full = {"status": "reference_pass", "complete": True, "cells": {}}
    with ZipFile(source, "w") as archive:
        archive.writestr("report.json", json.dumps(full))
        archive.writestr(
            "requested_plan.json",
            json.dumps({"config": {"baseline": {"weights": {"repo": "test/model"}}}}),
        )
    view = u1_bridge.display_report(full, source)
    assert view["details"]["report.json"] == {"archive": str(source), "member": "report.json"}
    assert view["model"] == "test/model"
    assert "u1-reference-" not in json.dumps(view)


def test_eval_report_same_view_and_debug_full_return(monkeypatch, tmp_path, capsys):
    full = {
        "status": "inconclusive",
        "complete": True,
        "cells": {},
        "worker_evidence": [{"technical": True}],
    }
    monkeypatch.setattr(u1_bridge, "evaluate", lambda *args: full)
    monkeypatch.setattr(u1_bridge, "offline_report", lambda *args: full)
    path = str(tmp_path / "result")
    outputs = []
    for argv in (["eval", "--config", "plan", "--output", path, "--quiet"], ["report", path]):
        monkeypatch.setattr(sys, "argv", ["guardrail-tuner", *argv])
        assert cli.main() == 0
        outputs.append(json.loads(capsys.readouterr().out))
    assert outputs[0] == outputs[1]
    monkeypatch.setattr(sys, "argv", ["guardrail-tuner", "report", path, "--debug"])
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out) == full


def test_v6_short_view_keeps_coverage_verdict_and_interval():
    full = {
        "status": "partial_oom",
        "complete": False,
        "result_version": 6,
        "acceptance_version": 1,
        "coverage": {"declared": 2, "available": 1, "measured": 1},
        "excluded_cells": ["B1/2"],
        "all_available_cells_faster": True,
        "all_available_cells_meet_threshold": True,
        "cells": {
            "B1/1": {
                "status": "passed",
                "complete": True,
                "verdict_status": "within_tolerance",
                "verdicts": {"status": "within_tolerance", "within_tolerance": True},
                "p95": {"ratio_interval_95": [0.6, 0.8]},
                "p95_reduction": {"ratio_interval_95": [0.6, 0.8]},
            }
        },
    }
    shown = report_summary(report_view(full))
    for key in (
        "status",
        "complete",
        "result_version",
        "acceptance_version",
        "coverage",
        "excluded_cells",
        "all_available_cells_faster",
        "all_available_cells_meet_threshold",
    ):
        assert shown[key] == full[key]
    assert shown["cells"]["B1/1"]["verdicts"]["within_tolerance"] is True
    assert shown["cells"]["B1/1"]["p95_reduction"] == full["cells"]["B1/1"]["p95_reduction"]
    assert shown["cells"]["B1/1"]["p95_ratio_interval_95"] == [0.6, 0.8]


@pytest.mark.parametrize("status,complete", [("partial_oom", False), ("rejected", True)])
def test_restricted_or_rejected_eval_is_not_full_pass(
    monkeypatch, tmp_path, capsys, status, complete
):
    monkeypatch.setattr(
        u1_bridge, "evaluate", lambda *args: {"status": status, "complete": complete, "cells": {}}
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "guardrail-tuner",
            "eval",
            "--config",
            "plan",
            "--output",
            str(tmp_path / "result"),
            "--quiet",
        ],
    )
    assert cli.main() == 1


def test_quiet_does_not_hide_structured_error(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))

    def evaluate(*args):
        cli_events.failure(MemoryError("PRIVATE"), phase="inference")
        return {"status": "incomplete", "complete": False}

    monkeypatch.setattr(u1_bridge, "evaluate", evaluate)
    monkeypatch.setattr(
        sys,
        "argv",
        ["guardrail-tuner", "eval", "--config", "p", "--output", str(tmp_path / "run"), "--quiet"],
    )
    assert cli.main() == 1
    output = capsys.readouterr()
    error = json.loads(output.err)
    assert error["phase"] == "inference"
    assert Path(error["diagnostic_path"]).is_file()
    assert "PRIVATE" not in output.out + output.err


@pytest.mark.parametrize(
    "record",
    [
        None,
        {"kind": "error", "phase": {}, "code": [], "error_type": [], "frames": None},
        {"kind": "error", "frames": [{"file": []}]},
    ],
)
def test_malformed_observation_is_not_fatal(record):
    cli_events.sanitize(record)


def test_broken_progress_stream_does_not_mask_original(monkeypatch):
    class Broken:
        def write(self, value):
            raise BrokenPipeError("PRIVATE")

        def flush(self):
            raise BrokenPipeError("PRIVATE")

    monkeypatch.setattr(sys, "stderr", Broken())
    with pytest.raises(KeyboardInterrupt):
        with cli_events.Observation():
            cli_events.stage("load")
            raise KeyboardInterrupt


def test_primary_inference_error_survives_cleanup_failure(monkeypatch):
    class Broken:
        def predict(self, inputs):
            raise ValueError("primary")

        def close(self):
            raise OSError("secondary")

    monkeypatch.setattr(u1_bridge, "load_native", lambda _: Broken())
    with pytest.raises(ValueError, match="primary"):
        u1_bridge.run_native({}, [])


def test_worker_exception_takes_precedence_over_transport_eof():
    runtime = u1_bridge.NativeInference.__new__(u1_bridge.NativeInference)
    runtime.diagnostics = [
        {
            "kind": "error",
            "phase": "load",
            "code": "checkpoint_access",
            "error_type": "GatedRepoError",
            "message": "PRIVATE",
        },
        {"kind": "error", "phase": "unknown", "code": "worker_response"},
    ]
    error = runtime.worker_failure()
    assert error.record["code"] == "checkpoint_access"
    assert error.record["phase"] == "load"
    assert "PRIVATE" not in json.dumps(error.record)


@pytest.mark.parametrize(
    "behavior,expected",
    [
        ("raise SystemExit(7)", "worker_exit"),
        ("import time; time.sleep(10)", "timeout"),
    ],
)
def test_evaluate_subprocess_early_exit_and_timeout(monkeypatch, tmp_path, behavior, expected):
    monkeypatch.setattr(
        "guardrail_tuner.model_env.resolve_environment", lambda config, **kwargs: config
    )
    monkeypatch.setattr(
        "guardrail_tuner.standard_data.prepare_data", lambda config, **kwargs: config
    )
    monkeypatch.setattr(u1_bridge, "read_document", lambda _: {})
    monkeypatch.setattr(
        u1_bridge,
        "validate_plan",
        lambda _: {
            "environment": "fake",
            "timeout_seconds": 0.1,
            "buckets": {"B1": {"min": 1, "max": 10}},
            "data": {"path": "fake", "manifest_sha256": "a" * 64},
        },
    )
    monkeypatch.setattr(u1_bridge, "_python", lambda _: sys.executable)
    original = subprocess.Popen
    children = []

    def popen(command, **kwargs):
        process = original([sys.executable, "-c", behavior], **kwargs)
        children.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises(cli_events.NativeFailure) as captured:
        u1_bridge.evaluate("plan", str(tmp_path / "run"), None)
    assert captured.value.record["code"] == expected
    assert all(child.poll() is not None for child in children)


def test_subprocess_stage_file_and_no_request_spam(capsys):
    with cli_events.Observation() as observation:
        code = (
            "from u1_benchmark import cli_events as e; e.stage('load'); "
            "e.stage('warmup'); e.stage('warmup'); e.stage('latency'); "
            "sum(range(1000)); e.stage('report')"
        )
        subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 4
    assert observation.errors == []
