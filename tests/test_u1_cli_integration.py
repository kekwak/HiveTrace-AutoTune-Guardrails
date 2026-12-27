"""No weights, network, or GPU required for the shared CLI orchestration contract."""

import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from guardrail_tuner.rules import compare_outputs
from guardrail_tuner.u1_bridge import execution, make_plan, validate_plan
from u1_benchmark import cli_integration
from u1_benchmark.core import digest, read, write
from u1_benchmark.v4_config import preparation_identity, validate_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["protectai", "nandi"])
def test_pilot_is_never_promoted_to_full_eval(tmp_path, name):
    from guardrail_tuner.u1_bridge import evaluate

    raw = preset(name)
    with pytest.raises(ValueError, match="--pilot"):
        make_plan(dict(raw, pilot=True), {})
    doc = plan(name)
    doc["config"]["pilot"] = True
    output = tmp_path / "eval"
    with patch("guardrail_tuner.model_env.resolve_environment", side_effect=AssertionError):
        with pytest.raises(ValueError, match="--pilot"):
            evaluate(doc, str(output), None, setup=True)
    with pytest.raises(ValueError, match="--pilot"):
        cli_integration.evaluate(doc, output, runner=Mock(side_effect=AssertionError))
    assert not output.exists()


def test_pilot_declined_before_hub_access(monkeypatch, tmp_path, capsys):
    import sys

    from guardrail_tuner import cli

    path = tmp_path / "baseline.json"
    write(path, dict(preset(), pilot=True))
    monkeypatch.setattr(sys, "argv", ["gt", "plan", "--config", str(path)])
    monkeypatch.setattr(cli, "inspect_model", Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit) as err:
        cli.main()
    assert err.value.code == 1
    assert "tools/benchmark.py run --pilot" in json.loads(capsys.readouterr().out)["action"]


def test_runner_cleanup_preserves_original_error_on_broken_pipe():
    import queue

    from guardrail_tuner.jsonl_process import PersistentJSONLRunner

    runner = PersistentJSONLRunner.__new__(PersistentJSONLRunner)
    runner.closed = False
    runner.process = Mock()
    runner.process.poll.return_value = 3
    runner.process.stdin.close.side_effect = BrokenPipeError()
    runner.process.stdout.close.side_effect = OSError()
    runner.requests = queue.Queue()
    runner.thread = Mock()
    runner.thread.is_alive.return_value = False
    with patch.object(runner, "_stop"):
        with pytest.raises(ValueError, match="original failure"):
            with runner:
                raise ValueError("original failure")
        runner.close()
    runner.process.stdin.close.assert_called_once()
    runner.process.stdout.close.assert_called_once()


def preset(name="protectai"):
    return read(ROOT / "configs/v4" / (name + ".json"))


def plan(name="protectai"):
    return make_plan(
        preset(name),
        {
            "rule_features": {
                "relative_positions": name == "protectai",
                "linear_attention": name == "accuknox",
            }
        },
    )


@pytest.mark.parametrize(
    "name,expected", [("protectai", ["c12", "c8", "u4", "u1"]), ("accuknox", ["c7"])]
)
def test_plan_keeps_full_native_contract(name, expected):
    original = validate_config(preset(name))["baseline"]
    value = plan(name)
    assert value["plan_version"] == 2
    assert value["config"]["baseline"] == original
    candidate = value["config"]["candidate"]
    assert candidate["execution"]["rules"] == expected
    assert preparation_identity(candidate) == preparation_identity(original)
    assert candidate["scoring"] == original["scoring"]
    assert candidate["weights"] == original["weights"]
    assert validate_plan(value)["candidate"] == candidate
    assert execution(value, "candidate")["variant"] == candidate


@pytest.mark.parametrize(
    "candidate",
    [
        [],
        [{"label": "a", "logits": []}],
        [{"label": "a", "logits": [float("nan")]}],
        [{"label": "a", "logits": [1, 2]}],
        [{"logits": [1]}],
    ],
)
def test_bad_outputs_cannot_pass_parity(candidate):
    assert not compare_outputs([{"label": "a", "logits": [1]}], candidate)["passed"]


@pytest.mark.parametrize("side", ["baseline", "candidate"])
@pytest.mark.parametrize("marker", [None, 2])
def test_mixed_plan_cannot_bypass_saved_parity_failure(side, marker):
    value = plan()
    standalone = execution(value, "candidate")
    value.update(plan_version=marker, execution=standalone, status="parity_failed")
    with pytest.raises(ValueError, match="top-level execution"):
        execution(value, side)
    with pytest.raises(ValueError, match="agreement"):
        execution({"execution": standalone, "status": "parity_failed"}, side)


@pytest.mark.parametrize("quality", [False, True])
@pytest.mark.parametrize("null_execution", [False, True])
def test_eval_rejects_mixed_document_before_runtime(tmp_path, quality, null_execution):
    from guardrail_tuner.eval_quality import quality_plan
    from guardrail_tuner.u1_bridge import evaluate

    value = plan()
    value["execution"] = None if null_execution else execution(value, "candidate")
    target = tmp_path / "mixed.json"
    write(target, value)
    with pytest.raises(ValueError, match="top-level execution"):
        if quality:
            quality_plan(str(target))
        else:
            evaluate(str(target), str(tmp_path / "out"), None)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("command", ["run", "serve"])
def test_standalone_has_no_baseline(tmp_path, monkeypatch, capsys, command):
    from guardrail_tuner import cli, u1_bridge

    native = plan()
    saved = execution(native, "candidate")
    document = {"execution": saved}
    assert (
        execution(document, "candidate", tmp_path)["variant"]["adapter"]
        == saved["variant"]["adapter"]
    )
    with pytest.raises(u1_bridge.BaselineUnavailable, match="--variant baseline"):
        execution(document, "baseline", tmp_path)
    path = tmp_path / "execution.json"
    write(path, document)
    monkeypatch.setattr(u1_bridge, "run_native", lambda *_: pytest.fail("unexpected inference"))
    monkeypatch.setattr(
        u1_bridge, "serve_native", lambda *a, **kw: pytest.fail("unexpected listener")
    )
    args = ["gt", command, "--config", str(path), "--variant", "baseline"]
    if command == "run":
        args += ["--text", "test"]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit) as error:
        cli.main()
    streams = capsys.readouterr()
    assert error.value.code == 1 and "--variant baseline" in streams.err
    diagnostic = json.loads(streams.out)
    assert diagnostic["code"] == "invalid_configuration" and "full v2 plan" in diagnostic["action"]


def test_saved_parity_failure_blocks_inference_but_speed_does_not():
    value = plan()
    value["evaluation"] = {"verdict_status": "changed", "status": "rejected"}
    with pytest.raises(ValueError, match="agreement"):
        execution(value, "candidate")
    assert execution(value, "baseline")["variant"] == value["config"]["baseline"]
    value["evaluation"] = {"verdict_status": "unchanged", "status": "inconclusive"}
    assert execution(value, "candidate")["variant"] == value["config"]["candidate"]


def fake_report(directory, save=True):
    state = read(Path(directory) / "status.json")
    return {"status": state["status"], "complete": state["status"] == "completed"}


def test_eval_runs_one_baseline_then_one_candidate(tmp_path):
    calls = []

    def runner(cfg, output):
        calls.append(deepcopy(cfg))
        return {"status": "baseline_complete" if cfg["mode"] == "baseline" else "inconclusive"}

    with patch.object(cli_integration, "report", fake_report):
        result = cli_integration.evaluate(plan(), tmp_path / "eval", runner=runner)
    assert result["complete"]
    assert [c["mode"] for c in calls] == ["baseline", "search"]
    assert "candidate" not in calls[0]
    assert calls[1]["baseline_ref"] == str(tmp_path / "eval/baseline")
    assert calls[0]["baseline"] == calls[1]["baseline"]
    assert calls[0]["batch_sizes_by_bucket"] == calls[1]["batch_sizes_by_bucket"]


@pytest.mark.parametrize("compatible", [False, True])
def test_reference_never_runs_baseline(tmp_path, compatible):
    calls = []
    status = {"status": "failed"}
    if compatible:
        status["reference_compatibility"] = {"status": "compatible"}
    with patch.object(cli_integration, "report", fake_report):
        cli_integration.evaluate(
            plan(),
            tmp_path / "eval",
            "/saved/reference.zip",
            runner=lambda cfg, out: calls.append(cfg) or status,
        )
    assert read(tmp_path / "eval/status.json")["baseline_reused"] is compatible
    assert len(calls) == 1
    assert calls[0]["mode"] == "search"
    assert calls[0]["baseline_ref"] == "/saved/reference.zip"


def test_partial_oom_baseline_is_reused_and_v6_acceptance_is_saved(tmp_path):
    calls = []
    result = {
        "status": "partial_oom",
        "complete": False,
        "result_version": 6,
        "acceptance_version": 2,
        "verdict_status": "within_tolerance",
    }
    with patch.object(cli_integration, "report", return_value=result):
        cli_integration.evaluate(
            plan(),
            tmp_path / "eval",
            runner=lambda cfg, out: calls.append(cfg) or {"status": "baseline_partial_oom"},
        )
    assert [cfg["mode"] for cfg in calls] == ["baseline", "search"]
    saved = read(tmp_path / "eval/.private/evaluated_plan.json")["evaluation"]
    assert saved == {
        "status": "partial_oom",
        "verdict_status": "within_tolerance",
        "result_version": 6,
        "acceptance_version": 2,
    }


@pytest.mark.parametrize("version", [4, 5])
def test_historical_evaluation_does_not_gain_v6_acceptance(tmp_path, version):
    with patch.object(
        cli_integration,
        "report",
        return_value={"status": "inconclusive", "complete": True, "result_version": version},
    ):
        cli_integration.evaluate(
            plan(), tmp_path / "eval", "/reference", runner=lambda *args: {"status": "inconclusive"}
        )
    saved = read(tmp_path / "eval/.private/evaluated_plan.json")["evaluation"]
    assert "acceptance_version" not in saved
    assert "result_version" not in saved


@pytest.mark.parametrize("status", ["partial_oom", "rejected"])
def test_report_keeps_restricted_or_rejected_speed_when_quality_incomplete(tmp_path, status):
    root = tmp_path / "eval"
    write(
        root / "status.json",
        {
            "status": "completed",
            "baseline_reused": True,
            "stages": [],
            "requested_config_sha256": "a" * 64,
        },
    )
    write(root / "candidate/status.json", {})
    write(root / "quality/status.json", {})
    candidate = {
        "status": status,
        "complete": False,
        "cells": {},
        "verdict_status": "within_tolerance",
        "speed_status": "passed",
        "memory_status": "passed",
        "result_version": 6,
        "acceptance_version": 1,
        "coverage": {"declared": 2, "available": 1, "measured": 1},
        "excluded_cells": ["B1/2"],
        "all_available_cells_faster": True,
        "all_available_cells_meet_threshold": True,
    }
    with patch(
        "u1_benchmark.v4_report.build",
        side_effect=lambda path, save: (
            candidate if path.name == "candidate" else {"quality": {}, "complete": False}
        ),
    ):
        result = cli_integration.report(root, save=False)
    assert result["status"] == status and result["complete"] is False
    for key in (
        "coverage",
        "excluded_cells",
        "result_version",
        "acceptance_version",
        "all_available_cells_faster",
        "all_available_cells_meet_threshold",
    ):
        assert result[key] == candidate[key]


def test_failed_baseline_keeps_partial_archive_and_skips_candidate(tmp_path):
    calls = []
    with patch.object(cli_integration, "report", fake_report):
        result = cli_integration.evaluate(
            plan(),
            tmp_path / "eval",
            runner=lambda cfg, out: calls.append(cfg) or {"status": "failed"},
        )
    assert len(calls) == 1
    assert result["status"] == "failed"
    assert (tmp_path / "eval.zip").is_file()
    assert (tmp_path / "eval/status.json").is_file()


def test_quality_does_not_read_speed_data_and_runs_once(tmp_path):
    value = plan()
    value["config"]["quality_data"] = {"path": "/private/quality", "manifest_sha256": "a" * 64}
    value["config"]["label_mapping"] = {
        "labels": ["safe", "unsafe"],
        "targets": {"0": "safe", "1": "unsafe"},
        "verdicts": {"SAFE": "safe", "INJECTION": "unsafe"},
    }
    calls = []
    with patch.object(cli_integration, "report", fake_report):
        cli_integration.evaluate(
            value,
            tmp_path / "eval",
            "/saved/baseline",
            runner=lambda cfg, out: calls.append(cfg) or {"status": "completed"},
        )
    assert [c["mode"] for c in calls] == ["search", "quality"]
    assert "data" not in calls[-1]
    assert "baseline_ref" not in calls[-1]


def test_archive_does_not_contain_private_plan(tmp_path):
    import zipfile

    value = plan("accuknox")
    value["private_annotation"] = "private_instruction_123"
    value["rules"]["annotation"] = "private_instruction_123"
    value["config"]["data"]["token"] = "private_instruction_123"
    value["config"]["baseline"]["preparation"]["questions"]["user"]["instructions"] = (
        "private_instruction_123"
    )
    value["config"]["candidate"]["preparation"] = deepcopy(
        value["config"]["baseline"]["preparation"]
    )
    with patch.object(cli_integration, "report", fake_report):
        cli_integration.evaluate(
            value, tmp_path / "eval", runner=lambda cfg, out: {"status": "failed"}
        )
    with zipfile.ZipFile(tmp_path / "eval.zip") as archive:
        assert not any(".private" in name for name in archive.namelist())
        assert all(
            b"private_instruction_123" not in archive.read(name) for name in archive.namelist()
        )


def test_external_settings_stay_in_private_plan(tmp_path):
    import zipfile

    cfg = preset()
    spec = cfg["baseline"]
    spec["adapter"] = {
        "module": "/tmp/custom.py",
        "source_sha256": "a" * 64,
        "dependencies": {},
    }
    sentinel = "EXTERNAL_PRIVATE_SENTINEL"
    spec["execution"]["hf_token"] = sentinel
    spec["quantization"] = {"baseline_identity": {"hf_token": sentinel}}
    spec["scoring"]["custom"] = {"annotation": sentinel}
    spec["preparation"]["prefix"] = sentinel
    document = make_plan(cfg, {"rule_features": {}})
    target = tmp_path / "eval"
    with patch.object(cli_integration, "report", fake_report):
        cli_integration.evaluate(document, target, runner=lambda *_: {"status": "failed"})
    private = read(target / ".private/evaluated_plan.json")
    assert private["config"]["baseline"]["execution"]["hf_token"] == sentinel
    with zipfile.ZipFile(tmp_path / "eval.zip") as archive:
        assert "requested_plan.json" in archive.namelist()
        assert all(sentinel.encode() not in archive.read(name) for name in archive.namelist())


def test_external_adapter_no_invented_rules():
    cfg = preset()
    cfg["baseline"]["adapter"] = {
        "module": "/tmp/custom.py",
        "source_sha256": "a" * 64,
        "dependencies": {},
    }
    value = make_plan(cfg, {"rule_features": {}})
    assert value["status"] == "no_applicable_rules"
    assert "candidate" not in validate_plan(value)


def test_invalid_rule_combinations_rejected():
    value = plan()
    value["config"]["candidate"]["execution"]["rules"] = ["not_a_rule"]
    with pytest.raises(ValueError):
        validate_plan(value)
    value = plan("accuknox")
    value["config"]["candidate"]["execution"]["rules"] = ["u1"]
    with pytest.raises(ValueError):
        validate_plan(value)


def test_cli_plan_and_eval_dispatch(tmp_path, monkeypatch, capsys):
    from guardrail_tuner import cli, u1_bridge

    cfg = tmp_path / "base.json"
    write(cfg, preset())
    monkeypatch.setattr(
        cli, "inspect_model", lambda *args: {"rule_features": {"relative_positions": True}}
    )
    monkeypatch.setattr(
        "sys.argv",
        ["guardrail-tuner", "plan", "--config", str(cfg), "--output", str(tmp_path / "plan.json")],
    )
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out)["plan_version"] == 2
    monkeypatch.setattr(
        u1_bridge, "evaluate", lambda *args: {"status": "inconclusive", "complete": True}
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "guardrail-tuner",
            "eval",
            "--config",
            str(tmp_path / "plan.json"),
            "--output",
            str(tmp_path / "eval"),
        ],
    )
    assert cli.main() == 0


@pytest.mark.model_runtime
def test_native_classifier_rules_keep_scores_and_release_activations(tmp_path):
    from test_u1_classifier_family import adapter

    from u1_benchmark.team_rules import RuleAdapter

    native = adapter(tmp_path, family="deberta", pos_att_type=["p2c", "c2p"], share_att_key=True)
    values = ["library", "The public library."]
    reference = native.request_batch(values)
    spec = deepcopy(native.spec)
    spec["execution"]["rules"] = ["c12", "c8"]
    ruled = RuleAdapter(native, spec, ["c12", "c8"])
    original_forward = native.model.forward
    try:
        ruled.prepare_batch_backend([values])
        answers = ruled.request_batch(values)
        assert [v["label"] for v in answers] == [v["label"] for v in reference]
        for a, b in zip(answers, reference):
            assert a["scores"] == pytest.approx(b["scores"], abs=1e-5)
        ruled.request_batch(["different words", "library"])
        assert ruled.request_batch(values) == answers
        assert all(getattr(m, "x", None) is None for m in native.model.modules())
    finally:
        model = native.model
        ruled.close()
        assert model.forward == original_forward


@pytest.mark.model_runtime
def test_fused_forward_does_not_reuse_same_input_buffer(tmp_path):
    import torch
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification

    from guardrail_tuner.rules import RuledModel

    model = DebertaV2ForSequenceClassification(
        DebertaV2Config(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
        )
    ).eval()
    reference = deepcopy(model)
    ruled = RuledModel(model, ["c12"], 0, strict=True)
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        ruled(input_ids=ids, attention_mask=mask)
        ids.fill_(4)
        actual = ruled(input_ids=ids, attention_mask=mask).logits
        expected = reference(input_ids=ids, attention_mask=mask).logits
    torch.testing.assert_close(actual, expected)


@pytest.mark.model_runtime
def test_fullgraph_compiles_relative_projection_rules(tmp_path, monkeypatch):
    import torch
    from test_u1_classifier_family import adapter
    from torch._dynamo.backends import registry

    from u1_benchmark.team_rules import RuleAdapter

    torch.set_num_threads(1)
    native = adapter(tmp_path, family="deberta", pos_att_type=["p2c", "c2p"], share_att_key=True)
    payloads = ["library.", "The public library."]
    expected = native.request_batch(payloads)
    original_lookup = registry.lookup_backend
    monkeypatch.setattr(
        registry,
        "lookup_backend",
        lambda backend: original_lookup("eager" if backend == "inductor" else backend),
    )
    spec = deepcopy(native.spec)
    spec["execution"]["rules"] = ["c12", "c8", "u4"]
    wrapped = RuleAdapter(native, spec, spec["execution"]["rules"])
    try:
        wrapped.prepare_batch_backend([payloads, [payloads[0]]])
        assert wrapped.compile_count > 0
        for actual, reference in zip(wrapped.request_batch(payloads), expected):
            assert actual["label"] == reference["label"]
            assert actual["scores"] == pytest.approx(reference["scores"], abs=1e-6)
    finally:
        wrapped.close()


def test_cli_error_never_prints_arbitrary_exception(tmp_path, monkeypatch, capsys):
    from guardrail_tuner import cli, u1_bridge

    def fail(*args):
        raise ValueError("PRIVATE-TEXT-AND-TOKEN")

    monkeypatch.setattr(u1_bridge, "evaluate", fail)
    monkeypatch.setattr(
        "sys.argv",
        ["guardrail-tuner", "eval", "--config", "missing", "--output", str(tmp_path / "result")],
    )
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    output = capsys.readouterr()
    assert stopped.value.code == 1
    assert json.loads(output.out)["error_type"] == "ValueError"
    assert "PRIVATE-TEXT-AND-TOKEN" not in output.out + output.err


def test_native_worker_reuses_model_but_not_requests(tmp_path):
    from io import StringIO
    from unittest.mock import Mock

    from test_u1_v4_execution import CPUAdapter, variant

    spec = variant()
    model = CPUAdapter(spec, tmp_path)
    model.prove_batch_backend = Mock(wraps=model.prove_batch_backend)
    model.prepare_batch_backend = Mock(wraps=model.prepare_batch_backend)
    requests = [
        {"operation": "load"},
        {"operation": "predict", "inputs": ["one", "two"]},
        {"operation": "predict", "inputs": ["three", "four"]},
    ]
    output = StringIO()
    with (
        patch("u1_benchmark.v4_evidence.configure_gpu"),
        patch("u1_benchmark.v4_adapters.load_adapter", return_value=model) as load,
    ):
        cli_integration.infer_session(
            {"variant": spec, "environment": "/fixture", "batch_size": 2},
            StringIO("".join(json.dumps(r) + "\n" for r in requests)),
            output,
            tmp_path,
        )
    values = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [v["status"] for v in values] == ["ready", "passed", "passed"]
    load.assert_called_once()
    model.prove_batch_backend.assert_called_once()
    assert [call.args[0] for call in model.prepare_batch_backend.call_args_list] == [
        [["one", "two"]],
        [["three", "four"]],
    ]
    assert model.requests == [["one", "two"], ["three", "four"]]
    assert model.closed


def test_outer_zip_report_survives_original_path_deletion(tmp_path):
    import shutil

    from test_u1_v4_report import Archive

    from guardrail_tuner.u1_bridge import offline_report
    from u1_benchmark.process import archive

    root = tmp_path / "eval"
    baseline = Archive(tmp_path / "external-baseline")
    candidate = Archive(root / "candidate", mode="search")
    candidate.reference(baseline)
    write(root / "requested_plan.json", {"plan_version": 2})
    write(
        root / "status.json",
        {
            "status": "completed",
            "baseline_reused": True,
            "stages": [],
            "requested_config_sha256": "a" * 64,
        },
    )
    before = offline_report(root)
    path = archive(root)
    shutil.rmtree(root)
    shutil.rmtree(baseline.root)
    after = offline_report(path)
    assert before == after
    assert after["complete"]


def test_team_quality_uses_saved_predictions_only(tmp_path):
    from test_u1_v4_report import Archive

    from u1_benchmark.v4_report import build

    quality = Archive(tmp_path / "quality", mode="quality")
    summary = build(quality.root, save=False)["quality"]
    assert cli_integration.team_quality(quality.root, summary)["status"] == "not_applicable"


@pytest.mark.parametrize("identity", [{"id": "q1"}, {"id_sha256": digest("q1")}])
def test_explicit_binary_quality_aggregation_and_mismatched_inputs(tmp_path, identity):
    root = tmp_path / "quality"
    write(
        root / "resolved_run.json",
        {
            "config": {
                "label_mapping": {
                    "labels": ["safe", "unsafe"],
                    "targets": {"bad": "unsafe"},
                    "verdicts": {"ALLOW": "safe", "BLOCK": "unsafe"},
                }
            },
            "quality_rows": [{**identity, "target": "bad", "slices": {"language": "ru"}}],
        },
    )
    for variant, label in [("baseline", "BLOCK"), ("candidate", "ALLOW")]:
        folder = root / "jobs" / variant
        write(
            folder / "job.json", {"stage": "quality", "variant": variant, "quality_batch_size": 1}
        )
        write(folder / "result.json", {"status": "passed"})
        (folder / "predictions.jsonl").write_text(
            json.dumps({"id": "q1", "status": "passed", "score": {"label": label}}) + "\n"
        )
    summary = {"quality_by_batch_size": {"1": {"baseline_to_candidate": {"status": "complete"}}}}
    value = cli_integration.team_quality(root, summary)
    assert value["status"] == "evaluated"
    assert value["by_batch_size"]["1"]["dataset"]["n_total"] == 1
    assert value["quality_preserved"] is None
    summary["quality_by_batch_size"]["1"]["baseline_to_candidate"]["status"] = (
        "blocked_input_mismatch"
    )
    assert (
        cli_integration.team_quality(root, summary)["by_batch_size"]["1"]["status"] == "unavailable"
    )


@pytest.mark.parametrize("command", ["run", "serve"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize(
    "evidence", [{"status": "parity_failed"}, {"rules": {"parity": {"passed": False}}}]
)
def test_saved_parity_failure_blocks_before_model_load(
    tmp_path, monkeypatch, capsys, command, mixed, evidence
):
    from guardrail_tuner import cli, u1_bridge

    load = Mock(side_effect=AssertionError("Model must not load"))
    serve = Mock(side_effect=AssertionError("HTTP listener must not start"))
    monkeypatch.setattr(u1_bridge, "load_native", load)
    monkeypatch.setattr(u1_bridge, "serve_http", serve)
    spec = preset()["baseline"]
    document = {
        "execution": {"version": 2, "batch_size": 1, "variant": spec},
        **evidence,
    }
    # Prove the same document is executable without the failed parity evidence.
    assert execution({"execution": document["execution"]}, "candidate", tmp_path)["version"] == 2
    with pytest.raises(ValueError, match="failed output agreement"):
        execution(document, "candidate", tmp_path)
    if mixed:
        document["plan_version"] = 2
    target = tmp_path / "failed-plan.json"
    target.write_text(json.dumps(document))
    args = ["guardrail-tuner", command, "--config", str(target)]
    if mixed:
        args.extend(["--variant", "baseline"])
    if command == "run":
        args.extend(["--text", "hello"])
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 1
    assert json.loads(capsys.readouterr().out)["error_type"] == "ValueError"
    load.assert_not_called()
    serve.assert_not_called()


def test_serve_loads_once_and_releases_runtime(monkeypatch):
    import asyncio
    from unittest.mock import Mock

    pytest.importorskip("fastapi")
    from httpx import ASGITransport, AsyncClient

    from guardrail_tuner import u1_bridge
    from guardrail_tuner.serving import create_app

    runtime = Mock(spec=["predict", "close"])
    runtime.predict.side_effect = lambda rows: [{"label": "safe"} for _ in rows]
    load = Mock(return_value=runtime)
    monkeypatch.setattr(u1_bridge, "load_native", load)

    def serve(load_runtime, port, **kwargs):
        assert port == 0
        assert kwargs.pop("host") == "127.0.0.1"
        app = create_app(load_runtime, **kwargs)

        async def exercise():
            async with (
                app.router.lifespan_context(app),
                AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
            ):
                for body in (
                    {"inputs": ["first"]},
                    {"messages": [{"role": "user", "content": "second"}]},
                ):
                    response = await client.post("/infer", json=body)
                    assert response.status_code == 200
                    assert response.json()["outputs"] == [{"label": "safe"}]
                response = await client.post("/infer", json={"messages": [{"role": "system"}]})
                assert response.status_code == 400
                assert (await client.get("/readyz")).status_code == 200

        asyncio.run(exercise())

    monkeypatch.setattr(u1_bridge, "serve_http", serve)
    config = {"variant": {"adapter": "fixture"}}
    u1_bridge.serve_native(config, 0)
    load.assert_called_once()
    assert load.call_args.args[0] == config
    assert runtime.predict.call_count == 2
    runtime.close.assert_called_once()


@pytest.mark.parametrize(
    "status,complete,effect,verdict,expected",
    [
        ("reference_pass", True, "applied", "unchanged", "candidate"),
        ("confirm_pass", True, "applied", "within_tolerance", "candidate"),
        ("reference_pass", True, None, "unchanged", "baseline"),
        ("reference_pass", True, "applied", "unstable", "baseline"),
        ("reference_pass", False, "applied", "unchanged", "baseline"),
        ("rejected", True, "applied", "changed", "baseline"),
        ("no_changes", True, "no_changes", "unchanged", "baseline"),
        ("inconclusive", True, "applied", "unchanged", "baseline"),
        ("partial_oom", False, "applied", "unchanged", "baseline"),
    ],
)
def test_launch_requires_applied_and_accepted(
    tmp_path, status, complete, effect, verdict, expected
):
    import argparse
    import shlex

    from guardrail_tuner.cli import _launch_info

    output = tmp_path / "eval with spaces"
    path = output / ".private/evaluated_plan.json"
    write(
        path,
        {
            **plan(),
            "evaluation": {
                "status": status,
                "verdict_status": verdict,
                "result_version": 6,
                "acceptance_version": 1,
            },
        },
    )
    result = {
        "status": status,
        "complete": complete,
        "verdict_status": verdict,
        "baseline": {"status": "baseline_complete"},
        "candidate": {"optimization_status": effect},
    }
    hint = _launch_info(argparse.Namespace(output=output, baseline_ref=None), result)
    assert shlex.split(hint["launch"]["command"]) == [
        "gt",
        "serve",
        "--config",
        str(path),
        "--variant",
        expected,
    ]


@pytest.mark.parametrize("reuse", [True, False])
@pytest.mark.parametrize("code", ["worker_exit", "timeout"])
def test_interrupted_eval_keeps_original_baseline_plan(tmp_path, monkeypatch, capsys, reuse, code):
    from test_u1_v4_report import Archive

    from guardrail_tuner import cli, u1_bridge
    from u1_benchmark import cli_events
    from u1_benchmark.v4_evidence import check_reference, read_reference
    from u1_benchmark.v4_report import build

    path = tmp_path / "plan.json"
    output = tmp_path / "eval"
    ref = tmp_path / "base"
    if reuse:
        baseline = Archive(ref)
        baseline.state["status"] = build(ref)["status"]
        write(ref / "status.json", baseline.state)
        saved = read_reference(ref)
        snapshot = saved["resolved"]
        document = make_plan({**baseline.cfg, "environment": "fixture"}, {"rule_features": {}})
        verified = check_reference(
            document["config"],
            saved,
            snapshot["source_inventory"],
            snapshot["input_indices"],
            snapshot["environment"],
        )
    write(path, document if reuse else plan())
    stages = [] if reuse else [{"name": "baseline", "status": "baseline_complete"}]

    def interrupt(*args):
        write(output / ".private/evaluated_plan.json", read(path))
        write(path, {"PRIVATE": "replaced input"})
        write(output / "status.json", {"baseline_reused": False, "stages": stages})
        if reuse:
            write(output / "candidate/status.json", {"reference_compatibility": verified})
        raise cli_events.NativeFailure(cli_events.error_record(code=code, phase="candidate"))

    monkeypatch.setattr(u1_bridge, "evaluate", interrupt)
    monkeypatch.setattr(cli_events, "persist", lambda *_: None)
    argv = ["gt", "eval", "--config", str(path), "--output", str(output)]
    monkeypatch.setattr("sys.argv", argv + (["--baseline-ref", str(ref)] if reuse else []))
    with pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 1
    shown = json.loads(capsys.readouterr().out)
    assert shown["plan_file"] == str(output / ".private/evaluated_plan.json")
    assert execution(read(shown["plan_file"]), "baseline")
    assert shown["launch"]["variant"] == "baseline"
    assert "archive" not in shown
    if reuse:
        assert read_reference(ref)["sha256"] == saved["sha256"]


def test_private_launch_snapshot_exists_before_measurement(tmp_path):
    import stat

    document = plan()
    output = tmp_path / "eval"

    def runner(config, directory):
        assert read(output / ".private/evaluated_plan.json") == document
        assert stat.S_IMODE((output / ".private").stat().st_mode) == 0o700
        raise KeyboardInterrupt()

    with patch.object(cli_integration, "report", fake_report):
        result = cli_integration.evaluate(document, output, runner=runner)
    assert result["status"] == "interrupted" and result["complete"] is False


@pytest.mark.parametrize("snapshot", [False, True])
@pytest.mark.parametrize(
    "baseline_status", ["running", "baseline_complete", "baseline_partial_oom"]
)
def test_interrupted_launch_requires_snapshot_and_completed_baseline(
    tmp_path, snapshot, baseline_status
):
    from argparse import Namespace

    from guardrail_tuner.cli import _launch_info

    source = tmp_path / "mutable.json"
    write(source, plan())
    output = tmp_path / "eval"
    write(output / "status.json", {"stages": [{"name": "baseline", "status": baseline_status}]})
    if snapshot:
        write(output / ".private/evaluated_plan.json", plan())
    hint = _launch_info(
        Namespace(output=output, baseline_ref=None, config=source), {}, interrupted=True
    )
    assert bool(hint) == (snapshot and baseline_status != "running")
    if hint:
        assert hint["plan_file"] != str(source)


@pytest.mark.parametrize("interrupted", [False, True])
@pytest.mark.parametrize("evidence", [None, {}, "compatible", {"status": "incompatible"}])
def test_unverified_reference_never_recommends_baseline(tmp_path, interrupted, evidence):
    from argparse import Namespace

    from guardrail_tuner.cli import _launch_info

    doc = plan()
    path = tmp_path / "plan.json"
    write(path, doc)
    output = tmp_path / "eval"
    args = Namespace(output=output, baseline_ref="missing.zip", config=path)
    # Old parents marked reuse from argument presence, even on a missing ZIP.
    write(output / "status.json", {"baseline_reused": True, "stages": []})
    if not interrupted:
        write(output / ".private/evaluated_plan.json", doc)
    if evidence is not None:
        write(output / "candidate/status.json", {"reference_compatibility": evidence})
    assert _launch_info(args, {"status": "failed"}, interrupted=interrupted) == {}


def test_interrupted_eval_ignores_existing_output(tmp_path, monkeypatch, capsys):
    from guardrail_tuner import cli, u1_bridge
    from u1_benchmark import cli_events

    path = tmp_path / "plan.json"
    write(path, plan())
    output = tmp_path / "old"
    write(output / "candidate/status.json", {"reference_compatibility": {"status": "compatible"}})
    write(output / "status.json", {"baseline_reused": True, "stages": []})
    monkeypatch.setattr(cli_events, "persist", lambda *_: None)
    monkeypatch.setattr(u1_bridge, "evaluate", Mock(side_effect=KeyboardInterrupt()))
    monkeypatch.setattr(
        "sys.argv",
        [
            "gt",
            "eval",
            "--config",
            str(path),
            "--output",
            str(output),
            "--baseline-ref",
            "unverified.zip",
        ],
    )
    with pytest.raises(SystemExit) as failure:
        cli.main()
    shown = json.loads(capsys.readouterr().out)
    assert failure.value.code == 1 and shown["code"] == "interrupted"
    assert "launch" not in shown


def test_verified_reference_survives_candidate_failure(tmp_path):
    from argparse import Namespace

    from guardrail_tuner.cli import _launch_info

    write(tmp_path / ".private/evaluated_plan.json", plan())
    args = Namespace(output=tmp_path, baseline_ref="base.zip")
    result = {
        "status": "failed",
        "candidate": {"reference_compatibility": {"status": "compatible"}},
    }
    assert _launch_info(args, result)["launch"]["variant"] == "baseline"


def test_external_adapter_plan_without_hf_config(tmp_path, monkeypatch, capsys):
    from guardrail_tuner import cli

    cfg = preset()
    cfg["baseline"]["adapter"] = {
        "module": "/tmp/example.py",
        "source_sha256": "a" * 64,
        "dependencies": {},
    }
    write(tmp_path / "config.json", cfg)
    monkeypatch.setattr(cli, "inspect_model", lambda *a: pytest.fail("unexpected HF access"))
    monkeypatch.setattr("sys.argv", ["gt", "plan", "--config", str(tmp_path / "config.json")])
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out)["status"] == "no_applicable_rules"
