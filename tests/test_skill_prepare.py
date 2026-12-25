"""Offline skill checks with the real prepare-data CLI and a synthetic CPU preparer."""

import importlib.util
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_u1_v4_data import BOUNDS, NativeFixture, variant

from guardrail_tuner import model_env, standard_data
from guardrail_tuner.u1_bridge import make_plan
from u1_benchmark import v4_data
from u1_benchmark.core import read, sha, write

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".agents/skills/optimize-guardrail/scripts/prepare.py"
spec = importlib.util.spec_from_file_location("skill_prepare", SCRIPT)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("GUARDRAIL_TUNER_DATA_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", forbidden)


def forbidden(*args, **kwargs):
    pytest.fail("unexpected access to data or environment")


def arguments(tmp_path, cfg, name="out.json"):
    write(tmp_path / "baseline.json", cfg)
    return [
        "--checkout",
        str(ROOT),
        "--config",
        str(tmp_path / "baseline.json"),
        "--output",
        str(tmp_path / name),
    ]


@pytest.fixture
def inputs(tmp_path):
    module = tmp_path / "fixture.py"
    module.write_text(
        "from u1_benchmark.core import digest\n"
        "from u1_benchmark.messages import content_hash\n"
        + inspect.getsource(NativeFixture)
        + "\nNativeFixture.prepare = NativeFixture.index\n"
        "create_preparer = NativeFixture\n"
        "def create(*args): raise AssertionError('inference forbidden')\n"
    )
    interpreter = tmp_path / "env/venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    cfg = {
        "schema_version": 4,
        "baseline": variant(),
        "buckets": BOUNDS,
        "batch_sizes_by_bucket": {"B1": [1, 4]},
        "environment": str(tmp_path / "env"),
    }
    cfg["baseline"]["adapter"] = {
        "module": str(module),
        "source_sha256": sha(module),
        "dependencies": {},
    }
    raw = tmp_path / "raw.jsonl"
    v4_data._jsonl(
        raw,
        [{"key": f"row-{i}", "body": f"PRIVATE {i}", "origin": {"record": i}} for i in range(400)],
    )
    request = {
        "schema_version": 4,
        "kind": "speed",
        "source": str(raw),
        "version": "v-test",
        "fields": {"id": "key", "text": "body", "provenance": "origin"},
        "provenance": {"source": "fixture"},
    }
    write(tmp_path / "import.json", request)
    return cfg, request


def test_scope_only_hive(tmp_path, monkeypatch):
    monkeypatch.setattr(model_env, "resolve_environment", forbidden)
    raw = {"schema_version": 4, "baseline": read(ROOT / "configs/v4/hive.json")["baseline"]}
    assert helper.main([*arguments(tmp_path, raw), "--plan-only"]) == 0
    cfg = read(tmp_path / "out.json")
    assert "data" not in cfg and cfg["environment"] == {"profile": "team-rtx"}
    assert cfg["buckets"] == {"B1": {"min": 1, "max": 2048}, "B2": {"min": 2049, "max": 4096}}
    assert cfg["batch_sizes_by_bucket"] == {"B1": [1], "B2": [1]}
    cells = make_plan(cfg, {"rule_features": {}})["rules"]["applicability"]["cells"]
    assert "u1" in cells["B1x1"]["eligible"] and "u1" in cells["B2x1"]["skipped"]
    assert helper.main(arguments(tmp_path, raw, "speed.json")) == 1
    assert not (tmp_path / "speed.json").exists()


def test_custom_cli_and_explicit_reuse(tmp_path, inputs, monkeypatch):
    cfg, request = inputs
    cmd = [
        sys.executable,
        "-B",
        SCRIPT,
        *arguments(tmp_path, cfg),
        "--import-spec",
        tmp_path / "import.json",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "created"
    assert "PRIVATE" not in result.stdout + result.stderr
    saved = read(tmp_path / "out.json")
    plan_file = tmp_path / "plan.json"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "guardrail_tuner.cli",
            "plan",
            "--config",
            tmp_path / "out.json",
            "--output",
            plan_file,
        ],
        check=True,
        capture_output=True,
    )
    plan = read(plan_file)
    assert plan["plan_version"] == 2
    assert plan["status"] == "no_applicable_rules"
    assert "candidate" not in plan["config"]
    rows, manifest = v4_data.verified(saved["data"]["path"], saved["data"]["manifest_sha256"])
    assert manifest["source_sha256"] == sha(request["source"])
    assert [r["provenance"]["record"] for r in rows] == list(range(400))
    monkeypatch.setattr(model_env, "resolve_environment", forbidden)
    saved["baseline"]["weights"]["revision"] = "c" * 40
    assert helper.main(arguments(tmp_path, saved, "reuse.json")) == 0
    assert read(tmp_path / "reuse.json") == saved
    assert helper.main(arguments(tmp_path, saved, "reuse.json")) == 1
    assert read(tmp_path / "reuse.json") == saved


def test_new_index_reuse_and_corruption(tmp_path, inputs, monkeypatch, capsys):
    cfg, request = inputs
    snapshot = tmp_path / "release"
    v4_data.prepare(
        {**request, "preparations": [{"name": "other", "buckets": BOUNDS, "spec": variant()}]},
        snapshot,
        NativeFixture,
    )
    checksum = sha(snapshot / "manifest.json")
    meta = {
        "manifest_sha256": checksum,
        "count": 400,
        "revision": "a" * 40,
        "repo": "fixture/data",
        "remote_path": "release",
    }
    catalog = {"snapshots": {"role-corpus-v4-20261112": meta}}
    monkeypatch.setattr(standard_data, "_catalog", lambda: catalog)
    downloads = []

    def local_file(filename, **kwargs):
        assert kwargs["revision"] == meta["revision"] and kwargs["token"] is False
        downloads.append(filename)
        return str(tmp_path / filename)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", local_file)
    calls = []
    resolve = model_env.resolve_environment

    def track(config, *, setup):
        assert "data" not in config
        calls.append(setup)
        return resolve(config, setup=setup)

    monkeypatch.setattr(model_env, "resolve_environment", track)
    assert helper.main(arguments(tmp_path, cfg)) == 0
    files = {"manifest.json", *read(snapshot / "manifest.json")["files"]}
    assert set(downloads) == {"release/" + name for name in files}
    monkeypatch.setattr("huggingface_hub.hf_hub_download", forbidden)
    saved = read(tmp_path / "out.json")
    directory = Path(saved["data"]["path"])
    assert directory != snapshot
    assert v4_data.verified(directory)[0] == v4_data.verified(snapshot)[0]
    assert sha(snapshot / "manifest.json") == checksum
    assert helper.main(arguments(tmp_path, cfg, "again.json")) == 0
    assert read(tmp_path / "again.json") == saved
    cfg["baseline"]["tokenizer"]["revision"] = "d" * 40
    assert helper.main([*arguments(tmp_path, cfg, "other.json"), "--setup-env"]) == 0
    assert read(tmp_path / "other.json")["data"] != saved["data"]
    assert calls == [False, True]
    monkeypatch.setattr(model_env, "resolve_environment", forbidden)
    (directory / "corpus.jsonl").unlink()
    cfg["baseline"]["tokenizer"]["revision"] = "b" * 40
    assert helper.main(arguments(tmp_path, cfg, "bad.json")) == 1
    (tmp_path / "cache" / checksum / "corpus.jsonl").write_text("PRIVATE")
    cfg["baseline"]["tokenizer"]["revision"] = "d" * 40
    assert helper.main(arguments(tmp_path, cfg, "bad.json")) == 1
    assert not (tmp_path / "bad.json").exists()
    assert "PRIVATE" not in capsys.readouterr().err


def test_shortage_not_published(tmp_path, inputs, capsys):
    cfg, request = inputs
    raw = Path(request["source"])
    v4_data._jsonl(raw, v4_data._lines(raw)[:7])
    args = [*arguments(tmp_path, cfg), "--import-spec", str(tmp_path / "import.json")]
    assert helper.main(args) == 1
    error = capsys.readouterr().err
    assert "not_ready" in error and "393" in error and "PRIVATE" not in error
    assert not (tmp_path / "out.json").exists()
    assert not list((tmp_path / ".gt-indices").iterdir())


def test_shipped_index_new_weights_no_environment(tmp_path, inputs, monkeypatch):
    cfg, request = inputs
    cfg.pop("environment")
    original = variant()
    cfg["baseline"] = {**original, "weights": {"repo": "fixture/new", "revision": "c" * 40}}
    preset = {**cfg, "baseline": original}
    snapshot = tmp_path / "snapshot"
    prepared = v4_data.prepare(
        {**request, "preparations": [{"name": "original", "buckets": BOUNDS, "spec": original}]},
        snapshot,
        NativeFixture,
    )
    checksum = prepared["manifest_sha256"]
    preset["data"] = {"path": "data/standard", "manifest_sha256": checksum}
    catalog = {
        "presets": {"example": "other"},
        "snapshots": {"other": {"count": 400, "manifest_sha256": checksum}},
    }
    monkeypatch.setattr(standard_data, "_catalog", lambda: catalog)
    monkeypatch.setattr(standard_data, "_presets", lambda: {"example": preset})
    cached = standard_data.preload_data("other", snapshot)
    monkeypatch.setattr(model_env, "resolve_environment", forbidden)
    assert helper.main(arguments(tmp_path, cfg)) == 0
    saved = read(tmp_path / "out.json")
    assert saved["data"] == {"path": str(cached), "manifest_sha256": checksum}
    assert saved["baseline"]["weights"] == cfg["baseline"]["weights"]
    (cached / "corpus.jsonl").unlink()
    assert helper.main(arguments(tmp_path, cfg, "broken.json")) == 1
    assert not (tmp_path / "broken.json").exists()


def test_reject_conflicting_inputs_and_checkout(tmp_path, inputs, monkeypatch):
    cfg, _ = inputs
    monkeypatch.setattr(model_env, "resolve_environment", forbidden)
    cfg["data"] = read(ROOT / "configs/v4/hive.json")["data"]
    args = arguments(tmp_path, cfg)
    assert helper.main([*args, "--import-spec", str(tmp_path / "import.json")]) == 1
    assert helper.main([*args, "--plan-only", "--checkout", str(tmp_path)]) == 1
    assert not (tmp_path / "out.json").exists()


def test_overlapping_grid_before_download_or_setup(tmp_path, inputs, monkeypatch):
    cfg, _ = inputs
    cfg["buckets"] = {**BOUNDS, "B2": {"min": 512, "max": 512}}
    cfg["batch_sizes_by_bucket"]["B2"] = [1]
    monkeypatch.setattr(standard_data, "standard_source", forbidden)
    monkeypatch.setattr(model_env, "resolve_environment", forbidden)
    assert helper.main([*arguments(tmp_path, cfg), "--setup-env"]) == 1
    assert not (tmp_path / "out.json").exists()
