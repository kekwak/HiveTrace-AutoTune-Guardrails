"""Offline integration of six-family planning, boundaries, evidence and profiles."""

import copy
import json
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guardrail_tuner import cli, u1_bridge
from tools import benchmark, build_six_model_locks
from u1_benchmark import environment, six_families, v4_adapters, v4_preparation
from u1_benchmark.rule_boundary import RuleBoundary
from u1_benchmark.rule_capabilities import capability, propose
from u1_benchmark.team_rules import RuleAdapter
from u1_benchmark.v4_config import validate_config
from u1_benchmark.v4_report import build, rule_effect_status

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("promptguard", "hf_sequence_classification", "classifier", ("c12", "c8", "u4", "u1")),
    ("gliguard", "gliner2_schema", "schema_encoder", ("c12", "c8", "u4", "u1")),
    ("opir_multilang", "gliclass", "model.model.encoder_model", ("c12", "c8", "u4", "u1")),
    ("opir_large", "gliclass", "model.model.encoder_model", ("c12", "c8", "u4", "u1")),
    ("lunaris", "dual_head", "multi_head_classifier", ("c12", "u4", "u1")),
)
FEATURES = {"relative_positions": True, "linear_attention": False, "causal_attention": False,
            "softcap_attention": False, "packed_encoder": False}


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def forbidden(*args, **kwargs):
        raise AssertionError("Network access is forbidden in six-family integration tests")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def preset(name):
    # Missing peer-owned presets are failures, never hidden behind a skip.
    return json.loads((ROOT / "configs/v4" / (name + ".json")).read_text())


def test_installing_rule_tensor_boundary_does_not_shadow_limit_probe():
    import torch
    native = SimpleNamespace(model=torch.nn.Linear(2, 2), tokenizer=SimpleNamespace(pad_token_id=0),
        metadata={}, compile_count=0, request_batch=Mock(),
        boundary=Mock(return_value=('edge', 'above')), close=Mock())
    native.rule_boundary = RuleBoundary(native.model, 'dual_head')
    adapter = RuleAdapter(native, preset('lunaris')['baseline'], ['c12'])
    try:
        adapter._install()
        assert adapter.boundary(512) == ('edge', 'above')
        native.boundary.assert_called_once_with(512)
    finally:
        adapter.close()


@pytest.mark.parametrize("name,adapter,target,rules", CASES)
def test_presets_validate_and_make_complete_native_plans(name, adapter, target, rules):
    raw = preset(name)
    original = copy.deepcopy(raw)
    checked = validate_config(raw)
    assert raw == original
    assert checked["baseline"]["adapter"] == adapter
    assert checked["mode"] == "baseline" and "candidate" not in checked
    plan = u1_bridge.make_plan(raw, {"rule_features": FEATURES})
    assert raw == original
    assert plan["plan_version"] == 2 and plan["status"] == "unverified"
    assert plan["rules"]["rules"] == list(rules)
    assert plan["config"]["baseline"] == checked["baseline"]
    assert (
        plan["config"]["candidate"]["execution"]["dtype"]
        == checked["baseline"]["execution"]["dtype"]
    )
    scope = plan["rules"]["applicability"]
    assert (scope["adapter"], scope["target"]) == (adapter, target)
    expected = {f"{b}x{s}" for b, sizes in checked["batch_sizes_by_bucket"].items() for s in sizes}
    assert set(scope["cells"]) == expected
    assert plan["config"]["batch_sizes_by_bucket"] == checked["batch_sizes_by_bucket"]
    assert plan["quality_evaluated"] is False
    assert plan["rules"]["source"]["integration_gpu_verified"] is False
    execution = u1_bridge.validate_plan(plan)
    assert execution["mode"] == "smoke"
    assert execution["candidate"]["execution"]["rules"] == list(rules)
    for cell, evidence in scope["cells"].items():
        if "u1" in rules:
            assert ("u1" in evidence["eligible"]) == (cell.rsplit("x", 1)[1] == "1")


def test_cuda_graph_batch_policy_is_explanatory_not_a_plan_identity():
    plan = u1_bridge.make_plan(preset("promptguard"), {"rule_features": FEATURES})
    cells = plan["rules"]["applicability"]["cells"]
    assert "u1" in cells["B1x1"]["eligible"]
    batch = cells["B1x256"]
    assert "u1" not in batch["eligible"] and "u4" in batch["eligible"]
    assert "Guardrail Tuner" in batch["skipped"]["u1"]
    expected = u1_bridge.validate_plan(plan)
    batch["skipped"]["u1"] = "CUDA graphs require batch_size=1"
    assert u1_bridge.validate_plan(plan) == expected


@pytest.mark.parametrize("name,adapter,target,rules", CASES)
def test_capabilities_follow_contract_not_checkpoint_name(name, adapter, target, rules):
    config = validate_config(preset(name))
    spec = copy.deepcopy(config["baseline"])
    spec["weights"] = {"repo": "fixture/not-a-known-checkpoint", "revision": "a" * 40}
    cap = capability(adapter)
    assert cap.target == target and cap.rules == rules
    assert capability(spec["weights"]["repo"]) is None
    assert capability({"name": adapter}) is None
    proposal = propose(spec, FEATURES, config["comparison"],
                       config["batch_sizes_by_bucket"], config["buckets"])
    assert proposal["rules"] == list(rules)
    without_relative = propose(
        spec, {**FEATURES, "relative_positions": False}, config["comparison"],
        config["batch_sizes_by_bucket"], config["buckets"],
    )
    assert without_relative["rules"] == [r for r in rules if r != "c8"]


@pytest.mark.parametrize("name,adapter", [
    ("gliguard", "gliner2_schema"), ("opir_multilang", "gliclass"),
    ("lunaris", "dual_head"), ("nandi", "nandi_generation"),
])
def test_registry_routes_preparation_and_runtime_without_constructing_models(
    monkeypatch, name, adapter,
):
    spec = preset(name)["baseline"]
    native_family = six_families.family(adapter)
    assert native_family is not None
    assert six_families.family(spec["weights"]["repo"]) is None
    assert six_families.family({"adapter": adapter}) is None
    assert v4_preparation.validate_settings(spec) == native_family.validate(spec)
    prepared, runtime = object(), object()
    prepare = Mock(return_value=prepared)
    create = Mock(return_value=runtime)
    monkeypatch.setattr(native_family, "create_preparer", prepare)
    monkeypatch.setattr(native_family, "create", create)
    assert v4_preparation.create_preparer(spec) is prepared
    assert v4_adapters.load_adapter(spec, Path("/unused-fixture")) is runtime
    prepare.assert_called_once_with(spec)
    create.assert_called_once_with(spec, Path("/unused-fixture"))


@pytest.mark.parametrize("name", ["opir_multilang", "opir_large", "gliguard", "lunaris", "nandi"])
def test_sdk_metadata_uses_native_encoder_or_backbone_source(tmp_path, monkeypatch, name):
    spec = preset(name)["baseline"]
    outer = tmp_path / "outer"
    outer.mkdir()
    encoder = outer / "encoder_config"
    encoder.mkdir()
    config = {"model_type": "fixture-encoder", "relative_attention": True}
    outer_config = ({"relative_attention": False, "encoder_config": config}
                    if spec["adapter"] == "gliclass" else config)
    if name == "gliguard":
        outer_config = {"relative_attention": False}
    (outer / "config.json").write_text(json.dumps(outer_config))
    (encoder / "config.json").write_text(json.dumps(config))
    source_path = Mock(return_value=outer)
    monkeypatch.setattr(v4_preparation, "source_path", source_path)
    result = u1_bridge.sdk_metadata(spec)
    assert result["rule_features"]["relative_positions"] is True
    selected = spec["sdk_assets"]["backbone"] if name == "lunaris" else spec["weights"]
    assert result["source"] == {
        k: selected[k] for k in ("repo", "revision", "file") if k in selected
    }
    if name == "gliguard":
        assert source_path.call_args_list[0].args == (spec["sdk_assets"]["config"], ["config.json"])
        assert source_path.call_args_list[1].args == (
            spec["weights"], ["encoder_config/config.json"],
        )
    else:
        source_path.assert_called_once_with(selected, ["config.json"])


def test_gliguard_plan_metadata_uses_weights_when_sdk_config_is_omitted(tmp_path, monkeypatch):
    spec = preset('gliguard')['baseline']
    spec['sdk_assets'] = {}
    validate_config({**preset('gliguard'), 'baseline': spec})
    (tmp_path / 'encoder_config').mkdir()
    (tmp_path / 'config.json').write_text('{}')
    (tmp_path / 'encoder_config/config.json').write_text('{"relative_attention":true}')
    reader = Mock(return_value=tmp_path)
    monkeypatch.setattr(v4_preparation, 'source_path', reader)
    assert u1_bridge.sdk_metadata(spec)['rule_features']['relative_positions']
    assert reader.call_args_list[0].args[0] == spec['weights']


@pytest.mark.parametrize("name,adapter,target,rules", CASES)
def test_plan_cli_automatically_selects_sdk_metadata(tmp_path, monkeypatch, capsys,
                                                   name, adapter, target, rules):
    metadata = {"rule_features": FEATURES}
    sdk, inspect = Mock(return_value=metadata), Mock(return_value=metadata)
    monkeypatch.setattr(u1_bridge, "sdk_metadata", sdk)
    monkeypatch.setattr(cli, "inspect_model", inspect)
    output = tmp_path / "plan.json"
    source = ROOT / "configs/v4" / (name + ".json")
    monkeypatch.setattr(sys, "argv", ["guardrail-tuner", "plan", "--config", str(source),
                                      "--output", str(output), "--debug"])
    assert cli.main() == 0
    saved = json.loads(output.read_text())
    assert json.loads(capsys.readouterr().out) == saved
    assert saved["rules"]["applicability"]["target"] == target
    assert saved["rules"]["rules"] == list(rules)
    if name == "promptguard":
        sdk.assert_not_called()
        weights = preset(name)["baseline"]["weights"]
        inspect.assert_called_once_with(weights["repo"], weights["revision"])
    else:
        inspect.assert_not_called()
        sdk.assert_called_once_with(preset(name)["baseline"])


def test_nandi_plan_declares_c12_but_excludes_it_by_v6_evidence(tmp_path, monkeypatch, capsys):
    metadata = {"rule_features": FEATURES}
    sdk, inspect = Mock(return_value=metadata), Mock(return_value=metadata)
    monkeypatch.setattr(u1_bridge, "sdk_metadata", sdk)
    monkeypatch.setattr(cli, "inspect_model", inspect)
    output = tmp_path / "plan.json"
    monkeypatch.setattr(sys, "argv", ["guardrail-tuner", "plan", "--config",
                                      str(ROOT / "configs/v4/nandi.json"),
                                      "--output", str(output), "--debug"])
    assert cli.main() == 0
    plan = json.loads(output.read_text())
    assert json.loads(capsys.readouterr().out) == plan
    sdk.assert_called_once_with(preset("nandi")["baseline"])
    inspect.assert_not_called()
    assert capability("nandi_generation").rules == ("c12",)
    assert plan["status"] == "no_applicable_rules"
    assert plan["rules"]["rules"] == []
    assert list(plan["rules"]["skipped"]) == ["c12"]
    assert "5-8 of 400" in plan["rules"]["skipped"]["c12"]
    scope = plan["rules"]["applicability"]
    assert (scope["adapter"], scope["target"]) == ("nandi_generation", "cached_generation")
    assert all(not cell["eligible"] for cell in scope["cells"].values())
    assert u1_bridge.validate_plan(plan)["mode"] == "baseline"
    with pytest.raises(ValueError, match="No candidate"):
        u1_bridge.execution(plan, "candidate")


def test_saved_nandi_c12_plan_allows_only_the_original_baseline(monkeypatch):
    # Recreate the plan before the evidence-based C12 exclusion.
    with monkeypatch.context() as old:
        old.setattr("u1_benchmark.rule_capabilities.contract_exclusions", lambda spec: {})
        old.setattr("u1_benchmark.team_rules.contract_exclusions", lambda spec: {})
        plan = u1_bridge.make_plan(preset("nandi"), {"rule_features": FEATURES})
    assert plan["status"] == "unverified"
    assert plan["rules"]["rules"] == ["c12"]
    original = copy.deepcopy(plan)
    assert u1_bridge.execution(plan, "baseline")["variant"] == original["config"]["baseline"]
    assert plan == original
    with pytest.raises(ValueError, match="Nandi C12"):
        u1_bridge.execution(plan, "candidate")
    with pytest.raises(ValueError, match="Nandi C12"):
        u1_bridge.validate_plan(plan)

    plan["config"]["baseline"]["execution"]["rules"] = ["c12"]
    with pytest.raises(ValueError, match="Nandi C12"):
        u1_bridge.execution(plan, "baseline")
    cells = original["rules"]["applicability"]["cells"]
    next(iter(cells.values()))["eligible"] = []
    with pytest.raises(ValueError, match="Saved rule scope"):
        u1_bridge.execution(original, "baseline")


def test_explicit_nandi_c12_rejected_before_loading(tmp_path, monkeypatch):
    spec = preset("nandi")["baseline"]
    spec["execution"]["rules"] = ["c12"]
    create = Mock()
    monkeypatch.setattr(six_families.family("nandi_generation"), "create", create)
    with pytest.raises(ValueError, match="Nandi C12 .*5-8 of 400 verdicts"):
        v4_adapters.load_adapter(spec, tmp_path)
    create.assert_not_called()
    with pytest.raises(ValueError, match="Nandi C12"):
        validate_config({**preset("nandi"), "mode": "smoke", "candidate": spec})


@pytest.mark.parametrize("kind,field", [("hidden", "last_hidden_state"), ("logits", "logits")])
def test_tensor_boundary_preserves_cpu_tensor_identity_and_output_type(kind, field):
    import torch
    from transformers.modeling_outputs import BaseModelOutput, SequenceClassifierOutput

    tensor = torch.arange(12, dtype=torch.float32, device="cpu").reshape(2, 2, 3)
    boundary = RuleBoundary(object(), kind)
    packed = boundary.tensors(SimpleNamespace(**{field: tensor}))
    assert packed is tensor
    restored = boundary.restore(packed)
    assert isinstance(restored, BaseModelOutput if kind == "hidden" else SequenceClassifierOutput)
    assert getattr(restored, field) is tensor
    assert boundary.tensors(restored) is tensor


def test_dual_head_rule_core_pack_unpack_preserves_both_heads_and_gradients():
    import torch

    injection = torch.tensor([[1.0, -2.0], [3.0, -4.0]], requires_grad=True, device="cpu")
    safety = torch.tensor([[-5.0, 6.0], [-7.0, 8.0]], requires_grad=True, device="cpu")
    target = object()
    boundary = RuleBoundary(target, "dual_head")
    ruled = RuleAdapter.__new__(RuleAdapter)
    ruled.spec = {"adapter": "dual_head"}
    ruled._rule_boundary = boundary
    ruled.original = Mock(return_value={"injection_logits": injection, "safety_logits": safety})
    ids = torch.tensor([[1, 2], [3, 4]], device="cpu")
    packed = ruled._build_core()({"input_ids": ids})
    ruled.original.assert_called_once_with(input_ids=ids)
    assert isinstance(packed, tuple) and len(packed) == 2
    assert packed[0] is injection and packed[1] is safety
    restored = boundary.restore(packed)
    assert set(restored) == {"injection_logits", "safety_logits"}
    assert restored["injection_logits"] is injection and restored["safety_logits"] is safety
    assert boundary.target is target
    (restored["injection_logits"].sum() + 2 * restored["safety_logits"].sum()).backward()
    assert torch.equal(injection.grad, torch.ones_like(injection))
    assert torch.equal(safety.grad, 2 * torch.ones_like(safety))


def record(*, version=2, applied=(), scopes=(), variant="candidate", already_active=()):
    proof = {"evidence_version": version, "requested": ["c12", "c8"], "applied": list(applied),
             "already_active": list(already_active), "skipped": {"c8": "absent structure"},
             "observed_scopes": list(scopes)}
    return ({"variant": variant, "stage": "preflight"}, {"status": "passed", "backend_proof": {
        "team_rules": proof}})


def test_version_two_all_skipped_or_already_active_is_no_changes():
    records = [record(already_active=["c12"]), record(scopes=[{
        "applied": [], "already_active": ["c12"], "skipped": {"c8": "absent structure"}}])]
    original = copy.deepcopy(records)
    assert rule_effect_status(records) == "no_changes"
    assert records == original


@pytest.mark.parametrize("applied,scopes", [
    (["c12"], []), ([], [{"applied": ["c12"]}]),
    ([], [{"applied": []}, {"applied": ["c8"]}]),
])
def test_any_version_two_applied_rule_is_not_noop(applied, scopes):
    assert rule_effect_status([record(), record(applied=applied, scopes=scopes)]) == "applied"


@pytest.mark.parametrize("records", [
    [], [record(variant="baseline")], [record(version=1)],
    [record(version=None)], [record(), record(version=1, applied=["c12"])],
    [({"variant": "candidate"}, {"backend_proof": {}})],
])
def test_historical_or_missing_candidate_evidence_does_not_change_report_semantics(records):
    assert rule_effect_status(records) is None


@pytest.mark.parametrize("invalid", [{}, {"applied": "c12"}, {"applied": ["u1"]},
                                     {"applied": [], "observed_scopes": [{}]}])
def test_requested_rules_require_valid_modern_evidence(invalid):
    job, value = record()
    value["backend_proof"]["team_rules"] = (
        dict(invalid, evidence_version=2, requested=["c12"]) if invalid else {}
    )
    with pytest.raises(ValueError, match="candidate_rule_proof"):
        rule_effect_status([(job, value)], required_rules=["c12"])


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("conflict", [
    {"applied": ["c12"], "already_active": ["c12"]},
    {"applied": ["c12"], "skipped": {"c12": "not applied"}},
    {"applied": [], "already_active": ["c12"], "skipped": {"c12": "not applied"}},
    {"applied": ["c12", "c12"]},
])
def test_rule_decisions_are_exclusive_within_each_scope(nested, conflict):
    job, value = record()
    proof = value["backend_proof"]["team_rules"]
    if nested:
        proof["observed_scopes"] = [conflict]
    else:
        proof.update(conflict)
    with pytest.raises(ValueError, match="invalid_candidate_rule_proof"):
        rule_effect_status([(job, value)])


@pytest.mark.parametrize("status", ["running", "failed", "timeout", "interrupted"])
def test_unfinished_run_with_all_timings_cannot_approve_cells(tmp_path, status):
    from test_u1_v4_report import Archive

    archive = Archive(tmp_path / "result", "confirm")
    archive.state["status"] = status
    archive.refreeze()
    report = build(archive.root, save=False)
    assert report["speed_status"] == "incomplete"
    assert "run_not_completed" in report["errors"]
    cell = report["cells"]["custom/4"]
    assert cell["status"] == cell["speed_status"] == "incomplete"
    assert not cell["faster"] and cell["p95"]["candidate_ms"] > 0


def test_invalid_rule_proof_cannot_retain_aggregate_speed_pass(tmp_path):
    from test_u1_v4_report import Archive

    archive = Archive(tmp_path / "result", "confirm")
    assert build(archive.root, save=False)["speed_status"] == "pass"
    invalid = record(applied=["u4"])[1]["backend_proof"]
    for path in archive.workers:
        if json.loads((path / "job.json").read_text())["variant"] == "candidate":
            archive.mutate(path, lambda value: value.update(backend_proof=invalid))
    archive.refreeze()
    result = build(archive.root, save=False)
    assert "invalid_candidate_rule_proof" in result["errors"]
    assert not result["complete"] and not result["all_cells_faster"]
    assert result["speed_status"] == "incomplete"
    assert result["cells"]["custom/4"]["status"] == "incomplete"


def test_baseline_rule_proof_cannot_turn_noop_candidate_into_applied():
    assert rule_effect_status([record(version=1, variant="baseline", applied=["c12"]),
                               record()]) == "no_changes"


def test_complete_noop_report_is_successful_but_never_speed_approval(
    tmp_path, monkeypatch, capsys,
):
    from test_u1_v4_report import Archive

    # Reuse authenticated offline artifacts, not a mock of the report builder.
    archive = Archive(tmp_path / "result", "confirm")
    archive.cfg["candidate"]["execution"]["rules"] = ["c12"]
    archive.refreeze()
    original = build(archive.root, save=False)
    assert original["complete"] is True and original["status"] == "confirm_pass"
    assert original["all_cells_meet_threshold"] is True
    for path in archive.workers:
        job = json.loads((path / "job.json").read_text())
        if job["variant"] == "candidate":
            proof = record(already_active=["c12"])[1]["backend_proof"]["team_rules"]
            archive.mutate(path, lambda value: value.update(
                backend_proof={"kernels": ["native"], "team_rules": copy.deepcopy(proof)}))
    archive.refreeze()
    report = build(archive.root)
    assert report["complete"] is True
    assert report["status"] == report["optimization_status"] == "no_changes"
    assert report["speed_status"] == "not_applicable"
    assert report["all_cells_faster"] is False
    assert report["all_cells_meet_threshold"] is False
    assert report["independently_confirmed"] is False
    assert report["quality"]["quality_evaluated"] is False
    assert not report["errors"]
    monkeypatch.setattr(sys, "argv", ["guardrail-tuner", "report", str(archive.root), "--debug"])
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out) == report


@pytest.mark.parametrize("failure", ["changed", "unstable", "interrupted", "below_target"])
def test_noop_does_not_hide_verdict_rejection_or_incomplete_run(tmp_path, failure):
    from test_u1_v4_report import Archive, answer

    archive = Archive(
        tmp_path / "result", "confirm", gain=.10 if failure == "below_target" else .30
    )
    archive.cfg["candidate"]["execution"]["rules"] = ["c12"]
    changed_score = answer("class_b")
    changed_score["scores"] = {"class_a": .3, "class_b": .6, "class_c": .1}
    for path in archive.workers:
        job = json.loads((path / "job.json").read_text())
        if job["variant"] != "candidate":
            continue
        proof = record(already_active=["c12"])[1]["backend_proof"]["team_rules"]
        archive.mutate(path, lambda value: value.update(
            backend_proof={"kernels": ["native"], "team_rules": copy.deepcopy(proof)}))
        if failure == "changed" and job["stage"] == "latency":
            def change_all(value):
                for row in value["rows"]:
                    row["scores"] = [copy.deepcopy(changed_score) for _ in row["ids"]]
            archive.mutate(path, change_all)
    if failure == "unstable":
        path = archive.worker("latency", "candidate")
        archive.mutate(path, lambda value: value["rows"][0]["scores"].__setitem__(
            0, copy.deepcopy(changed_score)))
    if failure == "interrupted":
        archive.state["status"] = "interrupted"
    archive.refreeze()
    report = build(archive.root, save=False)
    assert report["optimization_status"] == "no_changes"
    assert not report["all_cells_faster"] and not report["all_cells_meet_threshold"]
    if failure == "interrupted":
        assert report["complete"] is False
        assert report["status"] in ("partial", "incomplete")
    else:
        assert report["complete"] is True
        assert report["verdict_status"] == ("unchanged" if failure == "below_target" else failure)
        assert report["status"] == "rejected"


@pytest.mark.parametrize("profile", ["team-gliclass", "team-nandi"])
def test_setup_cli_accepts_new_profiles_without_setting_up_environment(
    tmp_path, monkeypatch, capsys, profile,
):
    execute = Mock(return_value={"status": "passed", "profile": profile})
    monkeypatch.setattr(benchmark, "execute", execute)
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "setup", "--environment", str(tmp_path),
                                      "--profile", profile])
    assert benchmark.main() == 0
    assert execute.call_args.args[0].profile == profile
    assert json.loads(capsys.readouterr().out)["profile"] == profile
    assert environment.extended_gpu("NVIDIA GeForce RTX 4090", profile)
    assert environment.extended_gpu("NVIDIA GeForce RTX 5090", profile)
    assert not environment.extended_gpu("Tesla T4", profile)


def test_generated_lock_names_and_text_match_environment_core(tmp_path, monkeypatch, capsys):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    base = {"run": "fixture-rtx", "packages": [{"name": "torch", "version": "2.11.0+cu130",
             "url": "https://example.invalid/torch.whl", "sha256": "a" * 64}]}
    source = checkout / "base.json"
    source.write_text(json.dumps(base))
    before = source.read_bytes()

    def prepared(base, profile, fetch):
        return {"status": "prepared", "gpu_checked": False, "lock": {
            **copy.deepcopy(base), "profile": profile, "run": profile + "-fixture"}}

    # Only dependency resolution is mocked; both real lock serializers and
    # environment profile dispatch must agree on the resulting artifacts.
    monkeypatch.setattr(build_six_model_locks, "build", prepared)
    monkeypatch.setattr(environment, "ROOT", checkout)
    output = checkout / "env"
    monkeypatch.setattr(sys, "argv", ["build_six_model_locks.py", "--base", str(source),
                                      "--output", str(output)])
    assert build_six_model_locks.main() == 0
    assert all(v["status"] == "prepared" for v in json.loads(capsys.readouterr().out).values())
    for profile, stem in (("team-gliclass", "team_gliclass"), ("team-nandi", "team_nandi")):
        runtime = tmp_path / profile
        setup = runtime / "setup"
        setup.mkdir(parents=True)
        (setup / "profile.json").write_text(json.dumps({"profile": profile}))
        assert environment.profile(runtime) == profile
        lock = environment.expected_lock(runtime)
        assert lock == json.loads((output / (stem + ".lock.json")).read_text())
        assert lock["packages"] == base["packages"]
        assert environment.rtx_requirements(lock) == (output / (stem + ".lock.txt")).read_text()
        assert "NOT verified" in environment.rtx_requirements(lock)
    assert source.read_bytes() == before
