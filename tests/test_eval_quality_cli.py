import builtins
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guardrail_tuner import cli, eval_quality, u1_bridge
from guardrail_tuner.quality import QualityRow
from guardrail_tuner.resources import UsageError


@pytest.mark.parametrize("flag", ["--quality", "--quality-only"])
def test_eval_quality_dispatch(tmp_path, monkeypatch, capsys, flag):
    from test_u1_cli_integration import plan

    destination = tmp_path / "run"
    configs = ({"side": "baseline"}, {"side": "candidate"})
    calls = []

    def speed(*args):
        calls.append("speed")
        destination.mkdir()
        return {"complete": True}

    def quality(pair, output):
        assert pair == configs
        assert output == destination / "quality"
        calls.append("quality")

    monkeypatch.setattr(u1_bridge, "evaluate", speed)
    monkeypatch.setattr(u1_bridge, "read_document", lambda _: plan())
    monkeypatch.setattr(u1_bridge, "display_report", lambda *args: {})
    monkeypatch.setattr(eval_quality, "quality_plan", lambda path: configs)
    monkeypatch.setattr(eval_quality, "run_quality", quality)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "guardrail-tuner",
            "eval",
            "--config",
            "plan.json",
            "--output",
            str(destination),
            flag,
        ],
    )

    assert cli.main() == 0
    assert calls == (["speed", "quality"] if flag == "--quality" else ["quality"])
    assert json.loads(capsys.readouterr().out)["quality_report"].endswith("quality_report.json")


@pytest.mark.parametrize("fail", [False, True])
def test_pair_runs_one_runtime_at_a_time(tmp_path, monkeypatch, fail):
    active = []
    calls = []

    def load(config):
        side = config["side"]
        assert not active
        active.append(side)
        calls.append(side)

        def predict(inputs, *, quality):
            assert quality
            if fail and side == "candidate":
                raise ValueError("fixture failure")
            return [{"label": "OK" if value == "hello" else "H"} for value in inputs]

        return SimpleNamespace(predict=predict, close=lambda: active.remove(side))

    rows = [QualityRow("1", "hello", "safe"), QualityRow("2", "fixture", "unsafe")]
    monkeypatch.setattr(eval_quality, "load_rows", lambda adapter: (rows, {}))
    monkeypatch.setattr(eval_quality, "load_native", load)
    pair = tuple(
        {"side": side, "variant": {"adapter": "koala"}}
        for side in (
            "baseline",
            "candidate",
        )
    )
    output: Path = tmp_path / "quality"
    if fail:
        with pytest.raises(RuntimeError, match="Quality evaluation failed") as failure:
            eval_quality.run_quality(pair, output)
        assert "fixture failure" not in str(failure.value)
    else:
        eval_quality.run_quality(pair, output)
        assert (output / "quality_report.json").exists()
    assert calls == ["baseline", "candidate"]
    assert not active
    assert json.loads((output / "status.json").read_text())["status"] == (
        "incomplete" if fail else "complete"
    )


@pytest.mark.parametrize("interrupted", [True, False])
def test_quality_cleanup_preserves_primary_error(tmp_path, monkeypatch, interrupted):
    closed = []

    def predict(inputs, *, quality):
        if interrupted:
            raise KeyboardInterrupt
        return [{"label": "OK"} for _ in inputs]

    def close():
        closed.append(True)
        raise RuntimeError("forced termination")

    rows = [QualityRow("1", "hello", "safe"), QualityRow("2", "fixture", "unsafe")]
    monkeypatch.setattr(eval_quality, "load_rows", lambda adapter: (rows, {}))
    monkeypatch.setattr(
        eval_quality, "load_native", lambda config: SimpleNamespace(predict=predict, close=close)
    )
    config = {"variant": {"adapter": "koala"}}
    output = tmp_path / "quality"
    with pytest.raises(KeyboardInterrupt if interrupted else RuntimeError) as failure:
        eval_quality.run_quality((config, config), output)
    if not interrupted:
        assert str(failure.value.__cause__) == "forced termination"
    assert closed == [True]
    assert json.loads((output / "status.json").read_text())["status"] == "incomplete"


def test_worker_reports_over_limit_without_forward(tmp_path, monkeypatch):
    from io import StringIO

    from u1_benchmark import cli_integration, precision, v4_adapters, v4_evidence, v4_worker

    adapter = SimpleNamespace(limit=8, index=lambda _: {"total_tokens": 9}, close=lambda: None)

    class Guard:
        def __init__(self, model, *, required):
            pass

        def check(self):
            pass

        def call(self, operation, *args):
            return operation(*args)

    monkeypatch.setattr(precision, "PrecisionGuard", Guard)
    monkeypatch.setattr(v4_adapters, "load_adapter", lambda *args: adapter)
    monkeypatch.setattr(v4_evidence, "configure_gpu", lambda _: None)
    monkeypatch.setattr(v4_worker, "safe_metadata", lambda _: {})
    output = StringIO()
    cli_integration.infer_session(
        {"environment": "fixture", "variant": {"adapter": "koala"}, "batch_size": 1},
        StringIO(
            '{"operation":"load"}\n{"operation":"predict","inputs":["fixture"],"quality":true}\n'
        ),
        output,
        tmp_path,
    )
    assert json.loads(output.getvalue().splitlines()[1]) == {
        "status": "passed",
        "outputs": [{"status": "over_limit"}],
    }


@pytest.mark.parametrize("flag", ["--quality-only", "--quality"])
def test_native_quality_timeout_survives_cleanup_and_speed_events(
    tmp_path, monkeypatch, capsys, flag
):
    from test_u1_cli_integration import plan

    from u1_benchmark import cli_events

    destination = tmp_path / "run"
    pair = ({"variant": {"adapter": "koala"}},) * 2
    rows = [QualityRow("1", "PRIVATE", "safe")]
    runtime = Mock()
    diagnostic = cli_events.error_record(TimeoutError("PRIVATE"), phase="inference")
    runtime.predict.side_effect = cli_events.NativeFailure(
        {**diagnostic, "precision_error_type": "PrecisionError"}
    )
    runtime.close.side_effect = RuntimeError("PRIVATE cleanup")

    def speed(*args):
        destination.mkdir()
        cli_events.failure(RuntimeError("PRIVATE earlier event"), phase="preflight")
        return {"status": "partial_oom", "complete": False}

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(u1_bridge, "read_document", lambda _: plan())
    monkeypatch.setattr(u1_bridge, "evaluate", speed)
    monkeypatch.setattr(u1_bridge, "display_report", lambda *args: {})
    monkeypatch.setattr(eval_quality, "quality_plan", lambda _: pair)
    monkeypatch.setattr(eval_quality, "load_rows", lambda _: (rows, {}))
    monkeypatch.setattr(eval_quality, "load_native", lambda _: runtime)
    args = ["gt", "eval", "--config", "plan.json", "--output", str(destination), flag]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 1
    runtime.close.assert_called_once()
    captured = capsys.readouterr()
    shown = json.loads(captured.out)
    stored = Path(shown["diagnostic_path"]).read_text()
    for record in (shown, json.loads(stored)):
        assert (record["phase"], record["code"]) == ("inference", "timeout")
        assert record["error_type"] == "TimeoutError"
        assert record["precision_error_type"] == "PrecisionError"
    assert "PRIVATE" not in captured.out + captured.err + stored
    assert json.loads((destination / "quality/status.json").read_text())["status"] == "incomplete"
    if flag == "--quality":
        assert shown["speed"]["status"] == "partial_oom"
        assert shown["quality"]["code"] == "timeout"


@pytest.mark.parametrize("error", [RuntimeError("PRIVATE failure"), KeyboardInterrupt()])
def test_quality_failure_keeps_speed_result(tmp_path, monkeypatch, capsys, error):
    from test_u1_cli_integration import plan

    from u1_benchmark import cli_events
    from u1_benchmark.core import write

    destination = tmp_path / "run"
    configs = ({}, {})

    def speed(*args):
        destination.mkdir()
        (destination / "report.json").write_text('{"complete": true}')
        write(destination / ".private/evaluated_plan.json", plan())
        return {
            "complete": True,
            "status": "inconclusive",
            "baseline": {"status": "baseline_complete"},
        }

    def quality(*args):
        raise error

    monkeypatch.setattr(u1_bridge, "evaluate", speed)
    monkeypatch.setattr(
        u1_bridge,
        "read_document",
        lambda path: json.loads(Path(path).read_text()) if Path(path).exists() else plan(),
    )
    monkeypatch.setattr(u1_bridge, "display_report", lambda *args: {})
    monkeypatch.setattr(eval_quality, "quality_plan", lambda path: configs)
    monkeypatch.setattr(eval_quality, "run_quality", quality)
    monkeypatch.setattr(cli_events, "persist", lambda *_: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "guardrail-tuner",
            "eval",
            "--config",
            "plan.json",
            "--output",
            str(destination),
            "--quality",
        ],
    )
    with pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 1
    assert json.loads((destination / "report.json").read_text())["complete"]
    captured = capsys.readouterr()
    shown = json.loads(captured.out)
    assert shown["status"] == "failed" and shown["phase"] == "quality"
    assert shown["quality"]["status"] == "failed"
    assert shown["speed"]["status"] == "inconclusive"
    assert shown["speed"]["complete"] is True
    assert shown["speed"]["report_file"] == str(destination / "report.json")
    assert shown["launch"]["variant"] == "baseline"
    assert "PRIVATE" not in captured.out + captured.err


@pytest.mark.parametrize("flag", ["--quality", "--quality-only"])
@pytest.mark.parametrize("conflict", ["directory", "zip", "parent_file"])
def test_quality_output_conflicts_precede_setup(tmp_path, monkeypatch, capsys, flag, conflict):
    from u1_benchmark import cli_events

    destination = tmp_path / "run"
    if conflict == "directory":
        destination.mkdir()
    elif conflict == "parent_file":
        destination.write_text("regular file")
        destination = destination / "nested" / "run"
    else:
        destination.with_suffix(".zip").write_text("existing archive")
    calls = []
    monkeypatch.setattr(u1_bridge, "read_document", lambda _: {})
    monkeypatch.setattr(eval_quality, "quality_plan", lambda *a, **kw: calls.append("setup"))
    monkeypatch.setattr(cli_events, "persist", lambda *_: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["gt", "eval", "--config", "plan.json", "--output", str(destination), flag, "--setup-env"],
    )
    if flag == "--quality-only" and conflict == "zip":
        # A speed ZIP is irrelevant to a quality-only run.
        monkeypatch.setattr(eval_quality, "quality_plan", lambda *a, **kw: ({}, {}))
        monkeypatch.setattr(eval_quality, "run_quality", lambda *a: None)
        assert cli.main() == 0
        assert destination.with_suffix(".zip").read_text() == "existing archive"
    else:
        with pytest.raises(SystemExit) as failure:
            cli.main()
        assert failure.value.code == 1
        assert json.loads(capsys.readouterr().out)["status"] == "failed"
        assert calls == []


def test_quality_and_speed_share_snapshot_during_setup(tmp_path, monkeypatch, capsys):
    from test_u1_cli_integration import plan

    from guardrail_tuner import model_env, standard_data
    from u1_benchmark.core import read, write

    original = plan()
    source = tmp_path / "plan.json"
    destination = tmp_path / "run"
    write(source, original)
    calls = []

    def setup(config, *, setup):
        assert setup
        calls.append("setup")
        write(source, {"PRIVATE": "replaced during setup"})
        return config

    def worker(snapshot, output, baseline_ref, config):
        saved = read(snapshot)
        assert saved["config"]["candidate"] == original["config"]["candidate"]
        assert saved["config"]["baseline"] == original["config"]["baseline"]
        output.mkdir()
        calls.append("speed")
        return {"status": "inconclusive", "complete": True}

    def quality(configs, output):
        assert configs[0]["variant"] == original["config"]["baseline"]
        assert configs[1]["variant"] == original["config"]["candidate"]
        calls.append("quality")

    monkeypatch.setattr(eval_quality, "_quality_imports", lambda: None)
    monkeypatch.setattr(eval_quality, "resolve_environment", setup)
    monkeypatch.setattr(model_env, "resolve_environment", setup)
    monkeypatch.setattr(standard_data, "prepare_data", lambda config: config)
    monkeypatch.setattr(u1_bridge, "_evaluate_worker", worker)
    monkeypatch.setattr(u1_bridge, "display_report", lambda *a: {})
    monkeypatch.setattr(eval_quality, "run_quality", quality)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gt",
            "eval",
            "--config",
            str(source),
            "--output",
            str(destination),
            "--quality",
            "--setup-env",
        ],
    )
    assert cli.main() == 0
    assert calls == ["setup", "setup", "speed", "quality"]
    assert "PRIVATE" not in capsys.readouterr().out


def test_quality_only_keeps_exclusive_output_creation(tmp_path, monkeypatch, capsys):
    from u1_benchmark import cli_events

    destination = tmp_path / "run"

    def setup(*args, **kwargs):
        destination.mkdir()
        (destination / "sentinel").write_text("keep")
        return ({}, {})

    monkeypatch.setattr(u1_bridge, "read_document", lambda _: {})
    monkeypatch.setattr(eval_quality, "quality_plan", setup)
    monkeypatch.setattr(eval_quality, "run_quality", lambda *a: pytest.fail("quality started"))
    monkeypatch.setattr(cli_events, "persist", lambda *_: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gt",
            "eval",
            "--config",
            "plan.json",
            "--output",
            str(destination),
            "--quality-only",
            "--setup-env",
        ],
    )
    with pytest.raises(SystemExit):
        cli.main()
    assert (destination / "sentinel").read_text() == "keep"
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


@pytest.mark.parametrize("flag", ["--quality", "--quality-only"])
@pytest.mark.parametrize("setup", [False, True])
@pytest.mark.parametrize("missing", ["huggingface_hub", "pyarrow.parquet"])
def test_quality_imports_fail_before_environment_and_speed(
    tmp_path, monkeypatch, capsys, flag, setup, missing
):
    from test_u1_cli_integration import plan

    from u1_benchmark import cli_events

    destination = tmp_path / "run"
    calls = []
    original_import = builtins.__import__

    def importing(name, *args, **kwargs):
        if name in {"huggingface_hub", "pyarrow.parquet"}:
            calls.append(name)
            if name == missing:
                raise ImportError("PRIVATE dependency failure")
            return SimpleNamespace(hf_hub_download=None, read_table=None)
        return original_import(name, *args, **kwargs)

    document = plan()
    monkeypatch.setattr(builtins, "__import__", importing)
    monkeypatch.setattr(u1_bridge, "read_document", lambda _: document)
    monkeypatch.setattr(eval_quality, "validate_plan", lambda _: {"baseline": {}, "candidate": {}})
    monkeypatch.setattr(eval_quality, "execution", lambda *args: {"variant": {"adapter": "koala"}})
    monkeypatch.setattr(
        eval_quality, "resolve_environment", lambda *a, **kw: pytest.fail("environment setup")
    )
    monkeypatch.setattr(u1_bridge, "evaluate", lambda *a, **kw: pytest.fail("speed evaluation"))
    monkeypatch.setattr(cli_events, "persist", lambda *_: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["gt", "eval", "--config", "plan.json", "--output", str(destination), flag]
        + (["--setup-env"] if setup else []),
    )
    with pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 1
    output = capsys.readouterr()
    assert "guardrail-tuner[quality]" in json.loads(output.out)["action"]
    assert "PRIVATE" not in output.out + output.err
    assert missing in calls
    assert not destination.exists()


def test_quality_validation_precedes_optional_imports(monkeypatch):
    monkeypatch.setattr(eval_quality, "read_document", lambda _: {})
    monkeypatch.setattr(eval_quality, "validate_plan", lambda _: {"baseline": {}})
    monkeypatch.setattr(eval_quality, "_quality_imports", lambda: pytest.fail("optional imports"))
    monkeypatch.setattr(
        eval_quality, "resolve_environment", lambda *a, **kw: pytest.fail("environment setup")
    )
    with pytest.raises(UsageError, match="requires a candidate"):
        eval_quality.quality_plan("plan.json", setup=True)


def test_quality_successful_imports_precede_environment(monkeypatch):
    calls = []
    monkeypatch.setattr(eval_quality, "read_document", lambda _: {})
    monkeypatch.setattr(eval_quality, "validate_plan", lambda _: {"baseline": {}, "candidate": {}})
    monkeypatch.setattr(eval_quality, "execution", lambda *args: {"variant": {"adapter": "koala"}})
    monkeypatch.setattr(eval_quality, "_quality_imports", lambda: calls.append("imports"))

    def environment(config, *, setup):
        assert setup
        calls.append("environment")
        return {"environment": "fixture"}

    monkeypatch.setattr(eval_quality, "resolve_environment", environment)
    pair = eval_quality.quality_plan("plan.json", setup=True)
    assert calls == ["imports", "environment"]
    assert all(side["environment"] == "fixture" for side in pair)


@pytest.mark.parametrize("setup", [False, True])
@pytest.mark.parametrize("missing", ["fastapi", "uvicorn"])
def test_serve_imports_fail_before_environment(monkeypatch, capsys, setup, missing):
    from u1_benchmark import cli_events

    calls = []

    def importing(name):
        calls.append(name)
        if name == missing:
            raise ImportError("PRIVATE dependency failure")
        return SimpleNamespace()

    monkeypatch.setattr(u1_bridge, "read_document", lambda _: {"execution": {"version": 2}})
    monkeypatch.setattr(u1_bridge, "execution", lambda *a: {})
    monkeypatch.setattr(cli, "import_module", importing)
    monkeypatch.setattr(
        cli, "resolve_environment", lambda *a, **kw: pytest.fail("environment setup")
    )
    monkeypatch.setattr(u1_bridge, "serve_native", lambda *a, **kw: pytest.fail("listener"))
    monkeypatch.setattr(cli_events, "persist", lambda *_: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["gt", "serve", "--config", "plan.json"] + (["--setup-env"] if setup else []),
    )
    with pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 1
    output = capsys.readouterr()
    assert "guardrail-tuner[serve]" in json.loads(output.out)["action"]
    assert "PRIVATE" not in output.out + output.err
    assert missing in calls


def test_serve_validation_precedes_optional_imports(monkeypatch, capsys):
    from u1_benchmark import cli_events

    monkeypatch.setattr(u1_bridge, "read_document", lambda _: {"execution": {"version": 2}})
    monkeypatch.setattr(u1_bridge, "execution", lambda *a: {})
    monkeypatch.setattr(cli, "import_module", lambda _: pytest.fail("optional imports"))
    monkeypatch.setattr(
        cli, "resolve_environment", lambda *a, **kw: pytest.fail("environment setup")
    )
    monkeypatch.setattr(cli_events, "persist", lambda *_: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["gt", "serve", "--config", "plan.json", "--port", "65536", "--setup-env"],
    )
    with pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 1
    assert json.loads(capsys.readouterr().out)["error_type"] == "ValueError"
