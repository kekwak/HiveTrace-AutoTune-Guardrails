"""External graph selection and comparison, without model downloads or GPU."""

import itertools
import json
import shutil
import sys
import zipfile
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import test_u1_v4_execution as fixture

from guardrail_tuner import cli, u1_bridge
from guardrail_tuner.resources import UsageError
from u1_benchmark import cli_integration, v4_runner
from u1_benchmark.core import read
from u1_benchmark.v4_config import preparation_identity
from u1_benchmark.v4_privacy import public_onnx
from u1_benchmark.v4_report import InvalidArtifact, verify_placement

ROOT = Path(__file__).resolve().parents[1]
GRAPH = {
    "path": "/not-present/private-graph-file.onnx",
    "sha256": "d" * 64,
    "size_bytes": 30,
    "external_data": [{"path": "private-parameter-file.bin", "sha256": "e" * 64, "size_bytes": 40}],
}
PLACEMENT = {
    "passed": True,
    "policy": "metadata-cpu-v1",
    "executed_providers": {"CUDAExecutionProvider": 12},
    "cpu_events": [],
    "failures": [],
}


def baseline(name="protectai"):
    return read(ROOT / "configs/v4" / f"{name}.json")


def planned(raw):
    with patch("u1_benchmark.onnx_artifact.describe", return_value=deepcopy(GRAPH)):
        return u1_bridge.make_onnx_plan(raw, GRAPH["path"])


@pytest.mark.parametrize("name", ["protectai", "gliner"])
def test_plan_bypasses_tuning_and_preserves_parity_gate(name, tmp_path, monkeypatch, capsys):
    raw = baseline(name)
    path = tmp_path / "plan.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gt",
            "plan",
            "--config",
            str(ROOT / "configs/v4" / f"{name}.json"),
            "--onnx",
            GRAPH["path"],
            "--output",
            str(path),
        ],
    )
    with (
        patch("u1_benchmark.onnx_artifact.describe", return_value=GRAPH) as inspect,
        patch("guardrail_tuner.cli.inspect_model", side_effect=AssertionError),
        patch("guardrail_tuner.u1_bridge.sdk_metadata", side_effect=AssertionError),
        patch("u1_benchmark.rule_capabilities.propose", side_effect=AssertionError),
    ):
        assert cli.main() == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["status"] == "provenance_unverified"
    assert shown["available_variants"] == ["baseline", "candidate"]
    assert shown["onnx"]["sha256"] == GRAPH["sha256"]
    assert GRAPH["path"] not in str(shown)
    assert 1 in inspect.call_args.args[2]
    plan = read(path)
    spec = u1_bridge.execution(plan, "candidate")["variant"]
    assert spec["execution"]["onnx_artifact"] == GRAPH
    assert spec["execution"]["runtime"] == "ort"
    assert "rules" not in spec["execution"]
    assert spec["scoring"] == raw["baseline"]["scoring"]
    assert preparation_identity(spec) == preparation_identity(raw["baseline"])
    plan["evaluation"] = {"verdict_status": "changed"}
    with pytest.raises(ValueError, match="agreement"):
        u1_bridge.execution(plan, "candidate")
    assert u1_bridge.execution(plan, "baseline")["variant"]["execution"]["runtime"] == "eager"
    del plan["config"]["candidate"]["execution"]["onnx_artifact"]
    with pytest.raises(UsageError, match="declaration"):
        u1_bridge.validate_plan(plan)


def test_no_mixed_plan_or_silent_reexport(tmp_path):
    with pytest.raises(UsageError):
        u1_bridge.make_onnx_plan(baseline("protectai_compile"), "x")
    with pytest.raises(UsageError):
        u1_bridge.make_onnx_plan(baseline("koala"), "x")
    plan = planned(baseline())
    with (
        patch("guardrail_tuner.model_env.resolve_environment", side_effect=AssertionError),
        patch("u1_benchmark.onnx_artifact._model_config", return_value={}),
    ):
        with pytest.raises(UsageError):
            u1_bridge.evaluate(plan, str(tmp_path / "run"), None)
    assert not (tmp_path / "run").exists()
    plan["config"]["candidate"]["execution"]["rules"] = ["u4"]
    with pytest.raises(ValueError):
        u1_bridge.validate_plan(plan)


def test_quality_shapes_and_independent_baseline_selection():
    raw = baseline()
    raw.update(
        quality_data=raw["data"],
        quality_batch_sizes=[8],
        label_mapping=fixture.MAPPING,
        batch_sizes_by_bucket={"B1": [1]},
    )
    with patch("u1_benchmark.onnx_artifact.describe", return_value=deepcopy(GRAPH)) as inspect:
        plan = u1_bridge.make_onnx_plan(raw, GRAPH["path"])
    assert inspect.call_args.args[2] == [1, 8]
    plan["config"]["candidate"]["execution"]["onnx_artifact"]["sha256"] = ""
    assert u1_bridge.execution(plan, "baseline")["variant"]["execution"]["runtime"] == "eager"
    with pytest.raises(ValueError):
        u1_bridge.execution(plan, "candidate")
    with pytest.raises(ValueError):
        u1_bridge.validate_plan(plan)


@pytest.mark.parametrize(
    "change",
    [
        {"executed_providers": {}},
        {"executed_providers": {"CPUExecutionProvider": 1}},
        {"executed_providers": {"CUDAExecutionProvider": 0}},
        {"executed_providers": {"CUDAExecutionProvider": 3, "CPUExecutionProvider": 1}},
        {"policy": "unknown"},
        {"failures": ["unexpected_provider"]},
    ],
)
def test_offline_rejects_contradictory_cuda_checks(change):
    with pytest.raises(InvalidArtifact):
        verify_placement({**PLACEMENT, **change})


def test_cpu_metadata_limits():
    cpu = {
        "node_sha256": "1" * 64,
        "op": "Gather",
        "inputs": [{"int64": [3]}],
        "outputs": [{"float": []}],
        "failures": [],
    }
    check = {
        **PLACEMENT,
        "cpu_events": [cpu],
        "executed_providers": {"CUDAExecutionProvider": 1, "CPUExecutionProvider": 1},
    }
    verify_placement(check)
    cpu["inputs"] = [{"int64": [5]}]
    with pytest.raises(InvalidArtifact):
        verify_placement(check)


def test_overlapping_local_inventory_is_rejected_before_output(tmp_path):
    raw = baseline()
    local = {"path": "/not-present", "inventory": {"private-graph-file.onnx": "a" * 64}}
    raw["baseline"]["weights"] = local
    with pytest.raises(UsageError, match="outside local model"):
        planned(raw)
    plan = planned(baseline())
    for side in ("baseline", "candidate"):
        plan["config"][side]["weights"] = local
    with pytest.raises(ValueError, match="outside local model"):
        cli_integration.evaluate(plan, tmp_path / "eval")
    assert not list(tmp_path.iterdir())


def test_killed_worker_does_not_leave_graph_copy(tmp_path):
    from u1_benchmark.process import invoke

    marker = tmp_path / "staged"
    code = """
import os, sys, time
from pathlib import Path
root = Path(os.environ["GT_ONNX_STAGING"])
copy = root / "graph.onnx"
copy.write_bytes(b"fixture")
Path(sys.argv[-1]).write_text(str(copy))
time.sleep(30)
"""
    with pytest.raises(TimeoutError):
        invoke([sys.executable, "-c", code, "_worker_v4", marker], tmp_path / "log", 1)
    assert not Path(marker.read_text()).parent.exists()


class ExternalComparison(fixture.Fixture):
    """Real schedule, worker logic, ZIP and report. Only timings and CUDA are synthetic."""

    def comparison(self, partial=False):
        raw = self.cfg("baseline", pilot=False)
        raw["baseline"] = baseline()["baseline"]
        if partial:
            raw["batch_sizes_by_bucket"]["custom"].append(4)
        plan = planned(raw)
        source = fixture.input_rows(400)
        self.torch.cuda.OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})

        def hook(adapter):
            if adapter.spec["execution"]["runtime"] == "ort":
                adapter.metadata.update(
                    ort_profile_active_during_latency=False,
                    ort={
                        "onnx_artifact": public_onnx(GRAPH),
                        "providers": ["CUDAExecutionProvider"],
                        "cpu_policy": "metadata-cpu-v1",
                        "placement_validations": [
                            {
                                **PLACEMENT,
                                "checked_shapes": [[3, i] for i in [*range(1, 10), 512]],
                            }
                        ],
                    },
                )
            elif partial:
                request = adapter.request_batch

                def limited(group):
                    if len(group) == 4:
                        raise self.torch.cuda.OutOfMemoryError("CUDA out of memory")
                    return request(group)

                adapter.request_batch = limited

        self.adapter_hook = hook

        def run(cfg, output):
            duration = 600000 if cfg["mode"] == "search" else 1000000
            clock = itertools.count(1, duration)
            with (
                patch.object(
                    fixture.worker.time, "perf_counter_ns", side_effect=lambda: next(clock)
                ),
                patch.object(v4_runner, "inputs", return_value=self.runner_inputs(cfg, source)),
            ):
                return v4_runner.run(cfg, output, launcher=self.launcher)

        output = self.root / "evaluation"
        result = cli_integration.evaluate(plan, output, runner=run)
        assert result["status"] == ("partial_oom" if partial else "provenance_unverified"), (
            result.get("candidate", {}).get("errors")
        )
        assert result["complete"] is not partial
        assert result["coverage"]["measured"] == 1
        assert result["cells"]["custom/3"]["status"] == "provenance_unverified"
        assert result["cells"]["custom/3"]["speed_status"] == "pass"
        assert result["onnx"]["total_bytes"] == 70
        assert result["onnx"]["provider"] == "CUDAExecutionProvider"
        assert result["onnx"]["automatic_acceptance"] is False
        assert result["rule_evidence"] == []
        assert u1_bridge.execution(read(output / ".private/evaluated_plan.json"), "candidate")
        archive = output.with_suffix(".zip")
        with zipfile.ZipFile(archive) as saved:
            for name in saved.namelist():
                content = saved.read(name) + name.encode()
                for marker in (
                    b"private-graph-file",
                    b"private-parameter-file",
                    fixture.SECRET.encode(),
                ):
                    assert marker not in content, name
        shutil.rmtree(output)
        rebuilt = u1_bridge.offline_report(archive)
        assert rebuilt == result
        assert u1_bridge.display_report(rebuilt, archive)["onnx"] == result["onnx"]

    def test_complete(self):
        self.comparison()

    def test_partial(self):
        self.comparison(partial=True)
