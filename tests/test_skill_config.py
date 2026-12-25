"""Offline checks for the config-only skill, independent of model environments."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from u1_benchmark import v4_config

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".agents/skills/prepare-guardrail-config/scripts/check.py"
spec = importlib.util.spec_from_file_location("skill_config", SCRIPT)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)
PRESETS = json.loads((ROOT / "configs/standard_data.json").read_text())["presets"]


def preset(name="protectai"):
    return json.loads((ROOT / f"configs/v4/{name}.json").read_text())


def check(tmp_path, config):
    path = tmp_path / "baseline.json"
    contents = json.dumps(config)
    path.write_text(contents)
    result = checker.check(path)
    assert path.read_text() == contents
    assert list(tmp_path.iterdir()) == [path]
    return result


@pytest.mark.parametrize("name", PRESETS)
def test_preset_declares_speed_without_touching_data(tmp_path, name):
    result = check(tmp_path, preset(name))
    assert result["status"] == "schema_valid"
    assert result["speed"] == "declared"
    assert not result["runtime_verified"] and not result["data_verified"]


def test_inference_and_partial_workloads_do_not_inherit_validator_defaults(tmp_path):
    cfg = preset()
    del cfg["batch_sizes_by_bucket"]
    assert check(tmp_path, cfg)["speed"] == "incomplete"
    del cfg["data"]
    assert check(tmp_path, cfg)["speed"] == "incomplete"
    del cfg["buckets"], cfg["environment"]
    assert check(tmp_path, cfg)["speed"] == "absent"
    cfg["environment"] = {"profile": "team-rtx", "packages": {"torch": "==1"}}
    assert check(tmp_path, cfg)["status"] == "not_verified"


def test_custom_quality_standalone_and_combined(tmp_path):
    cfg = json.loads((ROOT / "examples/u1_v4_quality.json").read_text())
    del cfg["batch_sizes_by_bucket"], cfg["buckets"]
    assert check(tmp_path, cfg)["status"] == "not_verified"
    cfg["quality_data"]["manifest_sha256"] = "a" * 64
    standalone = check(tmp_path, cfg)
    assert standalone["mode"] == "quality" and standalone["speed"] == "absent"
    assert check(tmp_path, dict(cfg, mode="baseline"))["status"] == "not_verified"
    profile = dict(cfg, environment={"profile": "team-rtx"})
    assert check(tmp_path, profile)["status"] == "not_verified"
    for key in ("data", "buckets", "batch_sizes_by_bucket"):
        cfg[key] = preset()[key]
    assert check(tmp_path, cfg)["status"] == "not_verified"
    cfg["mode"] = "baseline"
    assert check(tmp_path, cfg)["quality_data_declared"]
    del cfg["label_mapping"]
    assert check(tmp_path, cfg)["status"] == "not_verified"


def test_reject_non_baselines_before_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(
        v4_config, "validate_config", lambda *a, **kw: pytest.fail("unexpected validation")
    )
    cfg = preset()
    assert check(tmp_path, str(ROOT / "configs/v4/protectai.json"))["status"] == "not_verified"
    assert check(tmp_path, dict(cfg, candidate=cfg["baseline"]))["status"] == "not_verified"
    cfg["baseline"]["execution"]["rules"] = ["u1"]
    assert check(tmp_path, cfg)["status"] == "not_verified"
    cfg["baseline"]["execution"].pop("rules")
    cfg["baseline"]["adapter"] = {"module": "private.py"}
    assert check(tmp_path, cfg)["status"] == "not_verified"


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("data", "manifest_sha256"), "0" * 64),
        (("environment_lock",), {"path": "env.lock", "sha256": "0" * 64}),
        (("baseline", "weights", "revision"), "0" * 40),
        (("baseline", "tokenizer", "revision"), "0" * 40),
        (("baseline", "weights"), {"path": "model", "sha256": "0" * 64}),
        (("baseline", "tokenizer"), {"path": "assets", "inventory": {"a": "0" * 64}}),
        (("baseline", "sdk_assets", "runtime", "revision"), "0" * 40),
        (("baseline", "sdk_assets", "manifest", "config.json"), "0" * 64),
    ],
)
def test_zero_pins(tmp_path, path, value):
    cfg = preset("accuknox")
    parent = cfg
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    assert check(tmp_path, cfg)["reason"] == "check_source_pins"


def test_overlapping_bounds(tmp_path):
    cfg = preset()
    cfg["buckets"]["B2"] = {"min": 512, "max": 512}
    cfg["batch_sizes_by_bucket"]["B2"] = [1]
    assert check(tmp_path, cfg)["status"] == "not_verified"


def test_invalid_cli_input_is_private(tmp_path):
    path = tmp_path / "private.json"
    path.write_text('{"private": 1, "private": 2}')
    result = subprocess.run(
        [sys.executable, "-B", str(SCRIPT), str(path)], capture_output=True, text=True
    )
    assert result.returncode == 1
    assert json.loads(result.stdout) == {"status": "not_verified", "reason": "invalid_json"}
    assert not result.stderr
