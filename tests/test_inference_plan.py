"""Data-free planning and the speed boundary, without network or GPUs."""

import json
import sys

import pytest
from test_u1_cli_integration import preset

from guardrail_tuner import cli, eval_quality, standard_data
from guardrail_tuner import u1_bridge as bridge
from u1_benchmark import v4_config


def minimal(name="protectai"):
    return {"schema_version": 4, "baseline": preset(name)["baseline"]}


def test_inference_scope_is_not_a_speed_grid():
    plan = bridge.make_plan(minimal("hive"), {"rule_features": {}})
    cfg = bridge.validate_plan(plan)
    assert cfg["buckets"] == {"B1": {"min": 1, "max": 2048}, "B2": {"min": 2049, "max": 4096}}
    cells = plan["rules"]["applicability"]["cells"]
    assert "u1" in cells["B1x1"]["eligible"]
    assert "u1" in cells["B2x1"]["skipped"]
    assert cfg["environment"] == {"profile": "team-rtx"}
    plan["config"]["buckets"]["B1"]["max"] = 2049
    with pytest.raises(ValueError, match="scope"):
        bridge.validate_plan(plan)


@pytest.mark.parametrize("side", ["baseline", "candidate"])
def test_run_and_serve_without_data(monkeypatch, tmp_path, capsys, side):
    source, saved = tmp_path / "cfg.json", tmp_path / "plan.json"
    source.write_text(json.dumps(minimal()))
    monkeypatch.setattr(cli, "inspect_model", lambda *a: {"rule_features": {}})
    monkeypatch.setattr(standard_data, "prepare_data", lambda *a: pytest.fail("speed data"))
    monkeypatch.setattr(
        sys, "argv", ["gt", "plan", "--config", str(source), "--output", str(saved)]
    )
    assert cli.main() == 0
    view = json.loads(capsys.readouterr().out)
    assert view["proposed_optimizations"] and view["speed_data_declared"] is False
    assert "inference_scope" in view and "measurement" not in view
    seen = []
    monkeypatch.setattr(cli, "resolve_environment", lambda c, **kw: c)
    monkeypatch.setattr(cli, "import_module", lambda name: None)
    monkeypatch.setattr(bridge, "serve_native", lambda c, *a, **kw: seen.append(c))

    def run(config, inputs):
        seen.append(config)
        return {"outputs": [{"label": "SAFE"}]}

    monkeypatch.setattr(bridge, "run_native", run)
    for command, extra in (("run", ["--text", "PRIVATE"]), ("serve", [])):
        monkeypatch.setattr(
            sys, "argv", ["gt", command, "--config", str(saved), "--variant", side, *extra]
        )
        assert cli.main() == 0
        out = capsys.readouterr()
        assert "PRIVATE" not in out.err + out.out
    assert seen[0] == seen[1] == bridge.execution(bridge.read_document(saved), side)


@pytest.mark.parametrize("flags", [[], ["--quality"]])
def test_missing_speed_data_rejected_before_setup(tmp_path, monkeypatch, capsys, flags):
    saved = tmp_path / "inference.json"
    bridge.write_document(saved, bridge.make_plan(minimal(), {"rule_features": {}}))
    monkeypatch.setattr(eval_quality, "quality_plan", lambda *a, **kw: pytest.fail("quality setup"))
    monkeypatch.setattr(standard_data, "prepare_data", lambda *a: pytest.fail("speed lookup"))
    output = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        ["gt", "eval", "--config", str(saved), "--setup-env", "--output", str(output), *flags],
    )
    with pytest.raises(SystemExit):
        cli.main()
    assert "gt plan --config" in json.loads(capsys.readouterr().out)["action"]
    assert not output.exists()
    raw = preset()
    assert bridge.speed_plan(bridge.make_plan(raw, {"rule_features": {}}))["data"] == raw["data"]


def test_quality_only_without_speed(monkeypatch):
    doc = bridge.make_plan(minimal(), {"rule_features": {}})
    monkeypatch.setattr(eval_quality, "_quality_imports", lambda: None)
    monkeypatch.setattr(
        eval_quality, "resolve_environment", lambda c, **kw: {**c, "environment": "/env"}
    )
    pair = eval_quality.quality_plan(doc)
    assert [c["environment"] for c in pair] == ["/env", "/env"]
    with pytest.raises(ValueError, match="Speed mode requires data"):
        v4_config.validate_config({**doc["config"], "mode": "smoke", "environment": "/env"})


def test_empty_proposal_is_baseline_only():
    doc = bridge.make_plan(minimal("accuknox"), {"rule_features": {}})
    assert doc["status"] == "no_applicable_rules"
    bridge.execution(doc, "baseline")
    with pytest.raises(bridge.BaselineUnavailable):
        bridge.execution(doc, "candidate")


def test_ordinary_plan_keeps_lock_relative_to_cwd(tmp_path, monkeypatch):
    from u1_benchmark.core import sha

    monkeypatch.chdir(tmp_path)
    lock = tmp_path / "environment.lock.json"
    lock.write_text('{"fixture":true}')
    cfg = minimal()
    cfg["environment_lock"] = {"path": "./environment.lock.json", "sha256": sha(lock)}
    plan = tmp_path / "plans" / "plan.json"
    plan.parent.mkdir()
    bridge.write_document(plan, bridge.make_plan(cfg, {"rule_features": {}}))
    saved = bridge.execution(bridge.read_document(plan), "baseline")
    assert saved["environment_lock"] == cfg["environment_lock"]


def test_evaluated_plan_survives_cache_removal(tmp_path):
    from u1_benchmark.cli_integration import _launch_document
    from u1_benchmark.core import sha

    doc = bridge.make_plan(minimal(), {"rule_features": {}})
    lock = tmp_path / "original.json"
    lock.write_text('{"fixture":true}')
    doc["_launch_profile"] = "team-rtx"
    doc["config"].update(
        environment="/old/venv", environment_lock={"path": str(lock), "sha256": sha(lock)}
    )
    private = tmp_path / "private"
    private.mkdir()
    saved = _launch_document(doc, private)
    bridge.write_document(private / "evaluated_plan.json", saved)
    assert doc["config"]["environment"] == "/old/venv"
    lock.unlink()
    dest = private.rename(tmp_path / "relocated")
    moved = bridge.read_document(dest / "evaluated_plan.json")
    for variant in ("baseline", "candidate"):
        executable = bridge.execution(moved, variant)
        assert executable["environment"] == {"profile": "team-rtx"}
        assert executable["environment_lock"] == {
            "path": str(dest / "environment.lock.json"),
            "sha256": doc["config"]["environment_lock"]["sha256"],
        }


def test_manual_onnx_without_dataset():
    from test_onnx_comparison import planned

    doc = planned(minimal())
    assert "data" not in doc["config"]
    assert bridge.execution(doc, "candidate")["variant"]["execution"]["runtime"] == "ort"
    with pytest.raises(bridge.UsageError, match="indexed data"):
        bridge.speed_plan(doc)


@pytest.mark.parametrize("bad", ["buckets", "digest"])
@pytest.mark.parametrize("flags", [[], ["--quality"]])
def test_invalid_speed_contract_precedes_setup(tmp_path, monkeypatch, capsys, bad, flags):
    from guardrail_tuner import model_env

    raw = preset()
    if bad == "buckets":
        raw["buckets"]["B2"] = {"min": 512, "max": 512}
        raw["batch_sizes_by_bucket"]["B2"] = [1]
    else:
        raw["data"]["manifest_sha256"] = "0" * 64
    path = tmp_path / "plan.json"
    bridge.write_document(path, bridge.make_plan(raw, {"rule_features": {}}))
    monkeypatch.setattr(model_env, "resolve_environment", lambda *a, **kw: pytest.fail("setup"))
    monkeypatch.setattr(eval_quality, "quality_plan", lambda *a, **kw: pytest.fail("quality setup"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gt",
            "eval",
            "--config",
            str(path),
            "--output",
            str(tmp_path / "run"),
            "--setup-env",
            *flags,
        ],
    )
    with pytest.raises(SystemExit):
        cli.main()
    action = json.loads(capsys.readouterr().out)["action"]
    assert ("non-overlapping" if bad == "buckets" else "placeholder") in action
