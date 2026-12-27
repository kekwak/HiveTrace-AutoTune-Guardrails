"""External graph selection and comparison, without model downloads or GPU."""

import itertools
import json
import shutil
import sys
import zipfile
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import test_u1_v4_execution as fixture

from guardrail_tuner import cli, u1_bridge
from guardrail_tuner.resources import UsageError
from u1_benchmark import batch_ort, cli_integration, process, v4_report, v4_runner
from u1_benchmark.core import digest, read, sha, write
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
    with pytest.raises(InvalidArtifact, match="invalid_external_onnx_cpu_fields"):
        verify_placement(
            dict(check, checked_shapes=[[3, 8]], cpu_events=[dict(cpu, name=fixture.SECRET)]),
            closed=True,
        )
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


@pytest.mark.parametrize("difference", ["external_data", "target", "missing", "extra"])
def test_native_quality_cannot_be_joined_to_another_graph(tmp_path, difference):
    config = planned(baseline())["config"]
    config["candidate"]["execution"]["onnx_artifact"] = public_onnx(GRAPH)
    graph = v4_report.onnx_summary(config)
    quality = deepcopy(config)
    if difference == "external_data":
        other = deepcopy(GRAPH)
        other["external_data"][0]["sha256"] = "f" * 64
        quality["candidate"]["execution"]["onnx_artifact"] = public_onnx(other)
    elif difference == "target":
        quality["candidate"]["adapter"] = "gliner"
    elif difference == "missing":
        quality.pop("candidate")
    else:
        config.pop("candidate")
        graph = None
    write(tmp_path / "requested_plan.json", {"config": config})
    write(
        tmp_path / "status.json",
        {
            "status": "completed",
            "stages": [{"name": "quality"}],
            "baseline_reused": False,
            "requested_config_sha256": "a" * 64,
        },
    )
    for name in ("candidate", "quality"):
        write(tmp_path / name / "status.json", {})
    with (
        patch.object(
            v4_report,
            "build",
            side_effect=[
                {"complete": True, "onnx": graph},
                {"complete": True, "onnx": v4_report.onnx_summary(quality)},
            ],
        ),
        pytest.raises(ValueError, match="ONNX identity differs for quality"),
    ):
        cli_integration.report(tmp_path, save=False)


def test_duplicate_placement_paths_rejected(tmp_path):
    from u1_benchmark.v4_evidence import ConfigurationError, reference_folder

    path = tmp_path / "result.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("ort-placement/check.json", "{}")
        archive.writestr("ort-placement/./check.json", "{}")
    with pytest.raises(ConfigurationError, match="duplicate"), reference_folder(path):
        pytest.fail("Ambiguous proof was extracted")


def install_ort(adapter, *, omit_tail=False):
    if adapter.spec["execution"]["runtime"] != "ort":
        return
    adapter.metadata["ort"] = {"onnx_artifact": public_onnx(GRAPH)}
    seen = set()

    def prepare(groups):
        shapes = {
            (len(group), max(adapter.index(row)["total_tokens"] for row in group))
            for group in groups
            if not omit_tail or len(group) == 3
        } - seen
        if not shapes:
            return
        seen.update(shapes)
        event = {
            "op": "Gather",
            "name": fixture.SECRET,
            "inputs": [{"int64": [3]}],
            "outputs": [{"float": []}],
            "failures": [],
        }
        evidence = batch_ort.placement_evidence(
            {
                **PLACEMENT,
                "cpu_events": [event] * 918,
                "executed_providers": {"CUDAExecutionProvider": 1, "CPUExecutionProvider": 918},
            },
            shapes,
            None,
            external=True,
        )
        batch_ort.record_placement(adapter, evidence, seen, providers=["CUDAExecutionProvider"])

    adapter.prepare_batch_backend = prepare


class ExternalComparison(fixture.Fixture):
    """Real schedule, worker logic, ZIP and report. Only timings and CUDA are synthetic."""

    def comparison(self, partial=False):
        raw = self.cfg("baseline", pilot=False)
        raw["baseline"] = baseline()["baseline"]
        if partial:
            raw["batch_sizes_by_bucket"]["custom"].append(4)
        else:
            raw["profile_trace"] = True
            self.torch.profiler = MagicMock()
            profile = self.torch.profiler.profile.return_value.__enter__.return_value
            profile.export_chrome_trace.side_effect = lambda path: Path(path).write_text("{}")
        plan = planned(raw)
        source = fixture.input_rows(400)
        if not partial:
            indexer = fixture.CPUAdapter(fixture.variant(), ".")
            for row, text in zip(source[::8], ("Gather", "data", "int64", "op"), strict=False):
                row["messages"][0]["content"] = text
                row["index"] = indexer.index(row["messages"])
        self.torch.cuda.OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})

        def hook(adapter):
            if not partial or adapter.spec["execution"]["runtime"] == "ort":
                return install_ort(adapter)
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
                if not partial and name.endswith("result.json"):
                    assert b"cpu_events" not in content and b"node_sha256" not in content
                for marker in (
                    b"private-graph-file",
                    b"private-parameter-file",
                    fixture.SECRET.encode(),
                ):
                    assert marker not in content, name
        if not partial:
            candidate = output / "candidate"
            original = v4_report.rule_effect_status

            def fail_candidate(records, **kwargs):
                if any(job["variant"] == "candidate" for job, _ in records):
                    raise v4_report.InvalidArtifact("late_error")
                return original(records, **kwargs)

            with patch.object(v4_report, "rule_effect_status", fail_candidate):
                failed = v4_report.build(candidate, save=False)
            assert not failed["complete"] and "late_error" in failed["errors"]
            assert failed["cells"]["custom/3"]["status"] == "provenance_unverified"
            assert result["candidate"]["profile_status"] == "passed"
            assert read(candidate / "resolved_run.json")["reference_manifest_sha256"] == sha(
                candidate / "reference.json"
            )
            assert result["baseline"]["profile_status"] == "passed"
            reference = result["cells"]["custom/3"]["reference_diagnostics"]
            assert reference["profile_status"] == "unavailable"
            assert "reference_traces_not_embedded" in str(reference["profiles"])
            self.check_profile_integrity(candidate, result["speed_status"])
            profile = next(
                read(p)
                for p in (candidate / "jobs").glob("*/result.json")
                if read(p)["job"]["stage"] == "profile"
            )
            refs = profile["metadata"]["ort"]["placement_validations"]
            assert len(refs) == 2
            folder = candidate / "ort-placement"
            (folder / (refs[-1]["placement_sha256"] + ".json")).unlink()
            no_profile = v4_report.build(candidate, save=False)
            assert no_profile["profile_status"] == "failed"
            assert no_profile["speed_status"] == result["speed_status"]
            proof = next(p for p in folder.glob("*.json") if p.stem != refs[0]["placement_sha256"])
            assert len(read(proof)["placement"]["cpu_events"]) == 918
            evidence = v4_report.Evidence(output / "candidate")
            ref = {"placement_sha256": proof.stem}
            evidence._placement_shapes(ref, result["onnx"]["inventory_sha256"])
            with pytest.raises(InvalidArtifact, match="onnx_placement_graph_mismatch"):
                evidence._placement_shapes(ref, "a" * 64)
            proof.write_bytes(proof.read_bytes() + b" ")
            invalid = v4_report.build(output / "candidate", save=False)
            assert not invalid["complete"]
            assert "invalid_onnx_placement_digest" in str(invalid["errors"])
        shutil.rmtree(output)
        rebuilt = u1_bridge.offline_report(archive)
        assert rebuilt == result
        assert u1_bridge.display_report(rebuilt, archive)["onnx"] == result["onnx"]

    def check_profile_integrity(self, root, speed):
        trace = next((root / "jobs").glob("*/short.trace.json.gz"))
        original = trace.read_bytes()
        path = trace.parent / "result.json"
        result = read(path)
        hashes = result.pop("profile_sha256")
        write(path, result)
        assert v4_report.build(root, save=False)["profile_status"] == "failed"
        write(path, {**result, "profile_sha256": hashes})
        for change in ("modified", "missing"):
            if change == "modified":
                trace.write_bytes(original + b" ")
            else:
                trace.unlink()
            zipped = shutil.make_archive(str(self.root / change), "zip", root)
            for source in (root, zipped):
                rebuilt = u1_bridge.offline_report(source)
                assert rebuilt["profile_status"] == "failed"
                assert rebuilt["speed_status"] == speed
        trace.write_bytes(original)
        assert v4_report.build(root, save=False)["profile_status"] == "passed"

    def test_same_graph_does_not_allow_substituting_another_quality_run(self):
        raw = self.cfg("baseline", pilot=False)
        raw["baseline"] = baseline()["baseline"]
        raw["quality_data"] = {"path": "qaA", "manifest_sha256": "c" * 64}
        plan = planned(raw)
        self.adapter_hook = install_ort

        def run(cfg, output):
            rows = fixture.input_rows(5 if cfg["mode"] == "quality" else 400)
            clock = itertools.count(1, 600000 if cfg["mode"] == "search" else 1000000)
            with (
                patch.object(
                    fixture.worker.time, "perf_counter_ns", side_effect=lambda: next(clock)
                ),
                patch.object(v4_runner, "inputs", return_value=self.runner_inputs(cfg, rows)),
            ):
                return v4_runner.run(cfg, output, launcher=self.launcher)

        out = self.root / "joined"
        # Even a completely exhausted optional budget must preserve replay.
        with (
            patch.object(process, "OPTIONAL_ARCHIVE_LIMIT", 0),
            patch.object(process, "OPTIONAL_FILE_LIMIT", 0),
        ):
            result = cli_integration.evaluate(plan, out, runner=run)
        assert result["complete"] and result["quality_evaluated"]
        assert u1_bridge.offline_report(out.with_suffix(".zip")) == result
        assert u1_bridge.offline_report(out / "candidate.zip") == result["candidate"]
        assert read(out / "requested_plan.json")["stage_linkage_version"] == 1
        (out / "quality").rename(self.root / "original")
        cfg = deepcopy(plan["config"])
        cfg.update(mode="quality", quality_data={"path": "qaB", "manifest_sha256": "f" * 64})
        cfg.pop("data")
        for side in ("candidate", "baseline"):
            cfg[side]["weights"]["revision"] = "a" * 40
        other = self.root / "other"
        run(cfg, other)
        other.rename(out / "quality")
        assert v4_report.build(out / "quality", save=False)["complete"]
        zipped = shutil.make_archive(str(self.root / "mixed"), "zip", out)
        for source in (out, zipped):
            with pytest.raises(ValueError, match="quality"):
                u1_bridge.offline_report(source)

    def test_complete(self):
        self.comparison()

    def test_partial(self):
        self.comparison(partial=True)

    def test_preflight_cannot_hide_missing_shapes_with_empty_latency_batches(self):
        raw = self.cfg("baseline", pilot=False)
        raw["baseline"] = baseline()["baseline"]
        cfg = planned(raw)["config"]
        cfg["mode"] = "smoke"
        self.adapter_hook = install_ort
        root = self.root / "smoke"
        with patch.object(v4_runner, "inputs", return_value=self.runner_inputs(cfg)):
            v4_runner.run(cfg, root, launcher=self.launcher)
        assert v4_report.build(root, save=False)["status"] == "preflight_passed"

        path = next(
            p for p in (root / "jobs").glob("*/job.json") if read(p)["variant"] == "candidate"
        )
        job = read(path)
        result_path = path.parent / "result.json"
        result = read(result_path)
        checks = result["metadata"]["ort"]["placement_validations"]
        assert len(checks) == 2
        checks.pop(0)  # Keep only the valid boundary proof.
        job["batches"] = result["job"]["batches"] = []
        write(path, job)
        write(result_path, result)
        report = v4_report.build(root, save=False)
        assert report["status"] == "incomplete"
        assert "missing_external_onnx_shape" in report["errors"]

    def test_quality_without_applicable_inputs_does_not_require_placement(self):
        raw = self.cfg("baseline", pilot=False)
        raw["baseline"] = baseline()["baseline"]
        cfg = planned(raw)["config"]
        cfg.update(mode="quality", quality_data=cfg.pop("data"))
        self.adapter_hook = install_ort
        rows = fixture.input_rows()
        for row in rows:
            row.update(target_role="assistant", target_index=1)
        root = self.root / "excluded"
        with patch.object(v4_runner, "inputs", return_value=self.runner_inputs(cfg, rows)):
            v4_runner.run(cfg, root, launcher=self.launcher)
        report = u1_bridge.offline_report(root.with_suffix(".zip"))
        assert report["quality"]["quality_status"] == "partial_coverage"
        assert not report["quality"]["quality_evaluated"]
        assert not list((root / "ort-placement").glob("*.json"))

    def test_only_legacy_quality_runs_accept_inline_placement(self):
        raw = self.cfg("baseline", pilot=False)
        raw["baseline"] = baseline()["baseline"]
        cfg = planned(raw)["config"]
        cfg.update(mode="quality", quality_data=cfg.pop("data"))
        self.adapter_hook = install_ort
        freeze = v4_runner.immutable

        def legacy_freeze(path, value):
            if path.name == "resolved_run.json":
                value = dict(value)
                assert value.pop("onnx_placement_format") == "sha256-v1"
            return freeze(path, value)

        for legacy in (True, False):
            root = self.root / f"placement-{legacy}"
            with (
                patch.object(v4_runner, "inputs", return_value=self.runner_inputs(cfg)),
                patch.object(v4_runner, "immutable", legacy_freeze if legacy else freeze),
            ):
                v4_runner.run(cfg, root, launcher=self.launcher)
            assert v4_report.build(root, save=False)["complete"]
            path = next(
                p
                for p in (root / "jobs").glob("*/result.json")
                if read(p)["job"]["variant"] == "candidate"
            )
            result = read(path)
            checks = result["metadata"]["ort"]["placement_validations"]
            if not legacy:
                proof = root / "ort-placement" / (checks[0]["placement_sha256"] + ".json")
                checks.append(read(proof)["placement"])
                write(path, result)
                mixed = process.archive(root, target=self.root / "mixed-proof.zip")
                rejected = u1_bridge.offline_report(mixed)
                assert not rejected["complete"]
                assert "missing_onnx_placement_digest" in str(rejected["quality"]["errors"])
                checks.pop()
            for i, ref in enumerate(checks):
                proof = root / "ort-placement" / (ref["placement_sha256"] + ".json")
                checks[i] = read(proof)["placement"]
                proof.unlink()
            write(path, result)
            zipped = process.archive(root, target=self.root / f"inline-{legacy}.zip")
            for source in (root, zipped):
                report = u1_bridge.offline_report(source)
                assert report["complete"] is legacy
                if not legacy:
                    assert "missing_onnx_placement_digest" in str(report["quality"]["errors"])

        snapshot = root / "resolved_run.json"
        ledger = root / "status.json"
        for invalid in (None, "unknown"):
            write(snapshot, {**read(snapshot), "onnx_placement_format": invalid})
            write(ledger, {**read(ledger), "resolved_sha256": sha(snapshot)})
            with pytest.raises(InvalidArtifact, match="unsupported_onnx_placement_format"):
                v4_report.Evidence(root)

    def test_successful_quality_predictions_require_real_batches(self):
        raw = self.cfg("baseline", pilot=False)
        raw["baseline"] = baseline()["baseline"]
        cfg = planned(raw)["config"]
        cfg.update(mode="quality", quality_data=cfg.pop("data"))
        self.adapter_hook = install_ort
        root = self.root / "quality"
        with patch.object(v4_runner, "inputs", return_value=self.runner_inputs(cfg)):
            v4_runner.run(cfg, root, launcher=self.launcher)
        assert v4_report.build(root, save=False)["complete"]
        for reason, error in (
            ("passed", "invalid_quality_exclusion"),
            ("not_applicable", "unbatched_quality_prediction"),
        ):
            for path in (root / "jobs").glob("*/quality_plan.json"):
                plan = read(path)
                plan.update(excluded=dict.fromkeys(plan["ordered_ids"], reason), batches=[])
                write(path, plan)
                result = path.parent / "result.json"
                write(result, {**read(result), "quality_plan_sha256": digest(plan)})
            report = v4_report.build(root, save=False)
            assert not report["complete"]
            assert error in str(report["quality"]["errors"])

    def test_quality_requires_actual_tail_placement(self):
        raw = self.cfg("baseline", pilot=False)
        raw["baseline"] = baseline()["baseline"]
        cfg = planned(raw)["config"]
        cfg.update(mode="quality", quality_data=cfg.pop("data"))
        for omit in (False, True):
            self.adapter_hook = lambda adapter, omit=omit: install_ort(adapter, omit_tail=omit)
            output = self.root / f"quality-{omit}"
            with patch.object(v4_runner, "inputs", return_value=self.runner_inputs(cfg)):
                v4_runner.run(cfg, output, launcher=self.launcher)
            result = v4_report.build(output, save=False)
            if omit:
                assert not result["complete"]
                assert "missing_external_onnx_shape" in str(result["quality"]["errors"])
            else:
                assert result["complete"], result["errors"]
                assert {b for b, _ in result["onnx"]["checked_shapes"]} == {2, 3}
                team = cli_integration.team_quality(output, result["quality"])
                assert team["status"] == "evaluated"
                next((output / "ort-placement").glob("*.json")).unlink()
                invalid = v4_report.build(output, save=False)
                assert not invalid["complete"]
                team = cli_integration.team_quality(output, invalid["quality"])
                assert team["by_batch_size"]["3"] == {"status": "unavailable"}
                assert team["status"] == "unavailable"
