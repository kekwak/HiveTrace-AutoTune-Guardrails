import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from guardrail_tuner import cli, u1_bridge


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "guardrail_tuner.cli", *map(str, args)],
        text=True,
        capture_output=True,
        env=os.environ.copy(),
    )


@pytest.mark.parametrize("value", [False, 0, "", {}])
def test_inspect_rejects_invalid_architectures(tmp_path, value):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": value}))
    result = run_cli("inspect", tmp_path)
    assert result.returncode == 1
    assert "architectures must be a list of strings" in result.stderr


@pytest.mark.parametrize("value", [None, []])
def test_inspect_allows_missing_architecture_list(tmp_path, value):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": value}))
    result = run_cli("inspect", tmp_path)
    assert result.returncode == 0
    assert json.loads(result.stdout)["architectures"] == []


PRESETS = [
    path
    for path in sorted((Path(__file__).resolve().parents[1] / "configs/v4").glob("*.json"))
    if json.loads(path.read_text()).get("mode") == "baseline"
]


@pytest.mark.parametrize("preset", PRESETS, ids=lambda p: p.stem)
def test_pinned_shortcut_matches_explicit_plan(preset, tmp_path, monkeypatch, capsys):
    raw = json.loads(preset.read_text())
    baseline = raw["baseline"]
    weights = baseline["weights"]
    seen = []

    def metadata(repo, revision):
        seen.append((repo, revision))
        return {"rule_features": cli.rule_features({})}

    def sdk(spec):
        assert spec == baseline
        return metadata(spec["weights"]["repo"], spec["weights"]["revision"])

    monkeypatch.setattr(cli, "inspect_model", metadata)
    monkeypatch.setattr(u1_bridge, "sdk_metadata", sdk)
    for mode, args in (("shortcut", [weights["repo"]]), ("explicit", ["--config", str(preset)])):
        output = tmp_path / mode
        monkeypatch.setattr(sys, "argv", ["gt", "plan", *args, "--output", str(output), "--debug"])
        assert cli.main() == 0
        printed = capsys.readouterr()
        plan = json.loads(output.read_text())
        assert json.loads(printed.out) == plan
        assert plan["plan_version"] == 2
        assert plan["status"] in {"unverified", "no_applicable_rules"}
        if mode == "shortcut":
            assert weights["revision"] in printed.err and raw["environment"] in printed.err
            assert ("trust_remote_code" in printed.err) == (
                preset.stem in {"accuknox", "lunaris", "nandi"}
            )
            if raw["data"]["manifest_sha256"].startswith(("00000000", "NOT_READY")):
                assert "manifest_sha256" in printed.err
    assert (tmp_path / "shortcut").read_bytes() == (tmp_path / "explicit").read_bytes()
    assert seen == [(weights["repo"], weights["revision"])] * 2


@pytest.mark.parametrize("kind", ["local", "unknown", "mismatch", "ambiguous"])
def test_contract_required_without_guessing_or_writing(tmp_path, kind, monkeypatch, capsys):
    source = Path("configs/v4/protectai.json").read_text()
    model = json.loads(source)["baseline"]["weights"]["repo"]
    args = []
    if kind == "local":
        (tmp_path / "config.json").write_text('{"auto_map":{"AutoModel":"modeling_d3.D3Model"}}')
        model = str(tmp_path)
    elif kind == "unknown":
        model = "other/" + model.split("/")[1]
    elif kind == "mismatch":
        args = ["--revision", "a" * 40]
    else:
        directory = tmp_path / "configs/v4"
        directory.mkdir(parents=True)
        for name in ("a.json", "b.json"):
            (directory / name).write_text(source)
        monkeypatch.setattr(u1_bridge, "checkout", lambda: tmp_path)
        monkeypatch.setattr(u1_bridge, "_preset_paths", lambda root: list(directory.glob("*.json")))
    output = tmp_path / "plan.json"
    monkeypatch.setattr(sys, "argv", ["gt", "plan", model, *args, "--output", str(output)])
    monkeypatch.setattr(cli, "inspect_model", lambda *_: pytest.fail("unexpected lookup"))
    assert cli.main() != 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["status"] == "needs_inference_contract"
    assert "--config" in captured.err and not output.exists()


def test_preset_discovery_ignores_local_files(tmp_path, monkeypatch):
    folder = tmp_path / "configs/v4"
    folder.mkdir(parents=True)
    for name in ("pinned.json", "edited.json", "local.json"):
        (folder / name).write_text("{}")
    (folder / "linked.json").symlink_to(folder / "pinned.json")

    def git(args, **kwargs):
        if args[1] == "ls-tree":
            return "pinned.json\0edited.json\0linked.json\0"
        assert args[1] == "diff" and kwargs["cwd"] == folder
        return "edited.json\0"

    monkeypatch.setattr(subprocess, "check_output", git)
    assert u1_bridge._preset_paths(tmp_path) == [folder / "pinned.json"]


def test_staged_rename_does_not_admit_untracked_replacement(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "--template=")
    folder = tmp_path / "configs/v4"
    folder.mkdir(parents=True)
    original = folder / "preset.json"
    original.write_text('{"original":true}')
    git("add", "configs")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "preset")
    assert u1_bridge._preset_paths(tmp_path) == [original]
    git("mv", "configs/v4/preset.json", "configs/v4/renamed.json")
    original.write_text('{"replacement":true}')
    assert u1_bridge._preset_paths(tmp_path) == []


def test_revision_checks_weights_not_backbone(monkeypatch):
    from huggingface_hub import HfApi

    root = u1_bridge.checkout()
    path = root / "configs/v4/lunaris.json"
    raw = json.loads(path.read_text())
    spec = raw["baseline"]
    weights = spec["weights"]

    def info(self, repo_id, revision):
        assert repo_id == weights["repo"] and revision == "stable"
        return SimpleNamespace(sha=weights["revision"])

    monkeypatch.setattr(HfApi, "model_info", info)
    for ref in ("stable", weights["revision"]):
        assert u1_bridge.resolve_preset(root, weights["repo"], ref) == (path, raw)
    with pytest.raises(u1_bridge.PresetUnavailable, match="pinned weights"):
        u1_bridge.resolve_preset(root, weights["repo"], spec["sdk_assets"]["backbone"]["revision"])


@pytest.mark.parametrize("ref", [[], ["--revision", "v2"]])
def test_hub_error_not_a_missing_contract(monkeypatch, capsys, tmp_path, ref):
    import httpx
    import huggingface_hub
    from huggingface_hub.errors import GatedRepoError

    def denied(*args, **kwargs):
        request = httpx.Request("GET", "https://example.invalid")
        raise GatedRepoError("private detail", response=httpx.Response(403, request=request))

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", denied)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", denied)
    monkeypatch.setattr(u1_bridge.module("cli_events"), "persist", lambda *_: None)
    output = tmp_path / "plan"
    model = "codeintegrity-ai/promptguard"
    monkeypatch.setattr(sys, "argv", ["gt", "plan", model, *ref, "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        cli.main()
    captured = capsys.readouterr()
    assert error.value.code == 1 and not output.exists()
    assert json.loads(captured.out)["code"] == "checkpoint_access"
    assert "private detail" not in captured.out + captured.err


@pytest.mark.parametrize(
    "args",
    [
        ("model", "--device", "cuda"),
        ("model", "--config", "file"),
        ("--config", "file", "--revision", "main"),
    ],
)
def test_plan_rejects_invalid_options(args):
    assert run_cli("plan", *args).returncode == 2


@pytest.mark.parametrize("missing", [True, False])
def test_sdk_dependency_and_chained_errors(monkeypatch, capsys, tmp_path, missing):
    import httpx

    def fail(spec):
        if missing:
            raise ModuleNotFoundError("private", name="huggingface_hub")
        raise httpx.ConnectError("private") from OSError("private cause")

    monkeypatch.setattr(u1_bridge, "sdk_metadata", fail)
    monkeypatch.setattr(u1_bridge.module("cli_events"), "persist", lambda *_: None)
    output = tmp_path / "plan"
    monkeypatch.setattr(
        sys, "argv", ["gt", "plan", "convaiinnovations/laya", "--output", str(output)]
    )
    if missing:
        assert cli.main() == 1
    else:
        with pytest.raises(SystemExit, match="1"):
            cli.main()
    streams = capsys.readouterr()
    assert json.loads(streams.out)["code"] == ("hub_missing" if missing else "checkpoint_access")
    assert "private" not in streams.out + streams.err and not output.exists()


@pytest.mark.parametrize("debug", [False, True])
def test_run_outputs_metadata_only_in_debug(tmp_path, monkeypatch, capsys, debug):
    version = 2
    metadata = {"metadata": {"runtime": "native"}, "quality_evaluated": False}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"execution": {"version": version}}))
    outputs = [{"label": "OK", "logits": [1.0, 0.0]}]
    result = {"outputs": outputs, **metadata}
    calls = []

    def infer(config, inputs):
        calls.append(inputs)
        return result

    monkeypatch.setattr(u1_bridge, "execution", lambda *args: {"version": 2})
    monkeypatch.setattr(u1_bridge, "run_native", infer)
    args = ["guardrail-tuner", "run", "--config", str(plan_path), "--text", "test"]
    monkeypatch.setattr(sys, "argv", args + (["--debug"] if debug else []))

    assert cli.main() == 0
    assert calls == [["test"]]
    assert json.loads(capsys.readouterr().out) == (result if debug else {"outputs": outputs})


@pytest.mark.parametrize("command", ["run", "serve"])
@pytest.mark.parametrize("variant", ["baseline", "candidate"])
def test_reject_execution_v1_before_load(tmp_path, command, variant):
    path = tmp_path / "plan.json"
    path.write_text('{"execution":{"version":1}}')
    result = run_cli(command, "--config", path, "--variant", variant)
    assert result.returncode == 1 and result.stdout == ""
    assert "execution.version=1" in result.stderr and "gt plan --config" in result.stderr
