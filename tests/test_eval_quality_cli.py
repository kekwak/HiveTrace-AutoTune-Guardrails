import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from guardrail_tuner import cli, eval_quality, u1_bridge
from guardrail_tuner.quality import QualityRow


@pytest.mark.parametrize("flag", ["--quality", "--quality-only"])
def test_eval_quality_dispatch(tmp_path, monkeypatch, capsys, flag):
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
        with pytest.raises(RuntimeError, match="fixture failure"):
            eval_quality.run_quality(pair, output)
    else:
        eval_quality.run_quality(pair, output)
        assert (output / "quality_report.json").exists()
    assert calls == ["baseline", "candidate"]
    assert not active
    assert json.loads((output / "status.json").read_text())["status"] == (
        "incomplete" if fail else "complete"
    )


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


def test_quality_failure_keeps_speed_result(tmp_path, monkeypatch):
    destination = tmp_path / "run"
    configs = ({}, {})

    def speed(*args):
        destination.mkdir()
        (destination / "report.json").write_text('{"complete": true}')
        return {"complete": True}

    def quality(*args):
        raise RuntimeError("quality failure")

    monkeypatch.setattr(u1_bridge, "evaluate", speed)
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
            "--quality",
        ],
    )
    with pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 1
    assert json.loads((destination / "report.json").read_text())["complete"]
