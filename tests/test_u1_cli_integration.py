"""No weights, network, or GPU required for the shared CLI orchestration contract."""

import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from guardrail_tuner.rules import compare_outputs
from guardrail_tuner.u1_bridge import execution, make_plan, validate_plan
from u1_benchmark import cli_integration
from u1_benchmark.core import read, write
from u1_benchmark.v4_config import preparation_identity, validate_config

ROOT = Path(__file__).resolve().parents[1]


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
    "name,expected", [("protectai", ["c12", "c8", "u4", "u1"]), ("accuknox", ["c7", "c12"])]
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
@pytest.mark.parametrize("exported", [False, True])
def test_standalone_has_no_baseline(tmp_path, monkeypatch, capsys, command, exported):
    from guardrail_tuner import cli, u1_bridge

    native = plan()
    saved = execution(native, "candidate")
    if exported:
        saved["variant"] = {
            "adapter": "exported_sequence_classification",
            "weights": {"path": "model"},
            "tokenizer": {"path": "model"},
            "execution": {"runtime": "pytorch", "device": "cpu"},
        }
        monkeypatch.setattr(u1_bridge, "module", lambda *_: pytest.fail("unexpected checkout"))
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


def test_reference_never_runs_baseline(tmp_path):
    calls = []
    with patch.object(cli_integration, "report", fake_report):
        cli_integration.evaluate(
            plan(),
            tmp_path / "eval",
            "/saved/reference.zip",
            runner=lambda cfg, out: calls.append(cfg) or {"status": "inconclusive"},
        )
    assert len(calls) == 1
    assert calls[0]["mode"] == "search"
    assert calls[0]["baseline_ref"] == "/saved/reference.zip"


def test_partial_oom_baseline_is_reused_and_v6_acceptance_is_saved(tmp_path):
    calls = []
    result = {
        "status": "partial_oom",
        "complete": False,
        "result_version": 6,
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
        "acceptance_version": 1,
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


def test_external_adapter_no_invented_rules():
    cfg = preset()
    cfg["baseline"]["adapter"] = {
        "module": "/tmp/custom.py",
        "source_sha256": "a" * 64,
        "dependencies": {},
    }
    value = make_plan(cfg, {"rule_features": {}})
    assert value["status"] == "needs_inference_contract"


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


def test_explicit_binary_quality_aggregation_and_mismatched_inputs(tmp_path):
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
            "quality_rows": [{"id": "q1", "target": "bad", "slices": {"language": "ru"}}],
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
@pytest.mark.parametrize("family", ["native", "export"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize(
    "evidence", [{"status": "parity_failed"}, {"rules": {"parity": {"passed": False}}}]
)
def test_saved_parity_failure_blocks_before_model_load(
    tmp_path, monkeypatch, capsys, command, family, mixed, evidence
):
    from guardrail_tuner import cli, u1_bridge

    load = Mock(side_effect=AssertionError("Model must not load"))
    serve = Mock(side_effect=AssertionError("HTTP listener must not start"))
    monkeypatch.setattr(u1_bridge, "load_native", load)
    monkeypatch.setattr(u1_bridge, "serve_http", serve)
    spec = preset()["baseline"]
    if family == "export":
        spec = {
            "adapter": "exported_sequence_classification",
            "weights": {"path": "model"},
            "tokenizer": {"path": "model"},
            "execution": {"runtime": "pytorch", "device": "cpu"},
        }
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
