"""CPU-only resume contracts using real workers, evidence and offline reports."""

import itertools
import shutil
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import test_u1_capacity as capacity
import test_u1_v4_execution as fixture

from u1_benchmark import v4_evidence as evidence
from u1_benchmark import v4_report as report
from u1_benchmark import v4_runner as runner
from u1_benchmark.core import ROOT, read, sha, write
from u1_benchmark.v4_resume import resume_digest


class ResumeTests(fixture.Fixture):
    grid = capacity.CapacityTests.grid
    run_real = fixture.RealReportRunnerTests.run_real

    def setUp(self):
        super().setUp()
        self.duration = 1_000_000
        clock = itertools.count(1)
        self.enterContext(
            patch.object(
                fixture.worker.time,
                "perf_counter_ns",
                side_effect=lambda: self.duration * next(clock),
            )
        )
        self.rows = fixture.input_rows(400)
        self.config = self.grid("baseline")
        self.config["batch_sizes_by_bucket"]["custom"] = [2, 3, 4]

    def stopped(self, name="stopped", error=TimeoutError):
        target = self.root / name
        original_latency = fixture.worker.latency

        def interrupted_latency(adapter, rows, job, *args, **kwargs):
            if job["batch_size"] == 4 and job["phase"] == "baseline" and job["block"] == 1:
                raise error("synthetic interruption")
            return original_latency(adapter, rows, job, *args, **kwargs)

        def interrupted_launcher(args, log, timeout):
            self.launcher(args, log, timeout)
            args = [str(a) for a in args]
            if "_worker_v4" in args:
                group = read(args[args.index("--job") + 1])
                if read(group["jobs"][0])["batch_size"] == 4:
                    raise error("synthetic interruption")

        with (
            patch.object(runner, "inputs", return_value=self.runner_inputs(self.config, self.rows)),
            patch.object(fixture.worker, "latency", side_effect=interrupted_latency),
        ):
            state = runner.run(self.config, target, launcher=interrupted_launcher)
        self.assertEqual(state["status"], "timeout" if error is TimeoutError else "failed")
        self.assertEqual(state["error_type"], error.__name__)
        self.assertNotIn("report_error_type", state)
        self.assertEqual(len(state["stages"]), 24)
        self.assertTrue(all(s["status"] == "passed" for s in state["stages"][:18]))
        self.assertNotEqual(state["stages"][18]["status"], "passed")
        self.assertFalse(read(target / "summary.json")["complete"])
        self.launched.clear()
        self.adapters.clear()
        return target

    def assert_resume(self, value):
        self.assertEqual(value["reused_cells"], ["custom/2", "custom/3"])
        self.assertEqual(value["pending_cells"], ["custom/4"])

    def resume(self, source, name="resumed"):
        target = self.root / name
        with patch.object(
            runner, "inputs", return_value=self.runner_inputs(self.config, self.rows)
        ):
            receipt = resume_digest(source)
            plan = runner.plan(self.config, resume_baseline=source, resume_sha256=receipt)
            self.assertEqual(plan["status"], "ready", plan)
            self.assert_resume(plan["resume"])
            self.assertEqual(
                (
                    plan["model_loads"],
                    plan["model_worker_processes"],
                    plan["preflight_workers"],
                    plan["latency_workers"],
                ),
                (1, 1, 0, 1),
            )
            self.assertEqual(
                (
                    plan["preflight_stages"],
                    plan["latency_stages"],
                    plan["warmup_batches"],
                    plan["timed_batches"],
                    plan["timed_input_occurrences"],
                ),
                (1, 7, 140, 420, 1680),
            )
            self.assertEqual(
                (plan["profile_workers"], plan["memory_workers"], plan["quality_workers"]),
                (0, 0, 0),
            )
            self.assertFalse(plan["gpu_checked"])
            self.assertEqual(self.launched, [])
            self.assertEqual(self.adapters, [])
            state = runner.run(
                self.config,
                target,
                launcher=self.launcher,
                resume_baseline=source,
                resume_sha256=receipt,
            )
        self.assertEqual(state["status"], "baseline_complete", state)
        self.assertNotIn("report_error_type", state)
        self.assertEqual(read(target / "status.json"), state)
        summary = read(target / "summary.json")
        self.assertEqual(summary["status"], "baseline_complete", summary["errors"])
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["result_version"], 6)
        self.assert_resume(state["resume"])
        self.assert_resume(summary["resume"])
        self.assertEqual(len(self.adapters), 1)
        self.assertEqual(len(self.launched), 8)
        self.assertEqual(
            {(j["bucket"], j["batch_size"], j["variant"]) for j in self.launched},
            {("custom", 4, "baseline")},
        )
        self.assertEqual([j["stage"] for j in self.launched], ["preflight"] + ["latency"] * 7)
        self.assertEqual([j["stage_order"] for j in self.launched], list(range(8)))
        self.assertEqual({j["lifecycle_id"] for j in self.launched}, {"worker-00002"})
        self.assertEqual(
            [Path(j["preflight_path"]).parent.name for j in self.launched[1:]], ["00016"] * 7
        )
        self.assertEqual([s["path"] for s in state["stages"]], [f"jobs/{i:05d}" for i in range(24)])
        return target, summary

    @staticmethod
    def bytes_in(root):
        return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    def assert_rejected(self, source, cfg=None, rows=None, name="rejected", receipt=None):
        cfg = self.config if cfg is None else cfg
        rows = self.rows if rows is None else rows
        launch = Mock(side_effect=AssertionError("Invalid resume must not launch"))
        with patch.object(runner, "inputs", return_value=self.runner_inputs(cfg, rows)):
            receipt = receipt or resume_digest(source)
            plan = runner.plan(cfg, resume_baseline=source, resume_sha256=receipt)
            self.assertEqual(plan["status"], "not_ready", plan)
            self.assertFalse(plan["gpu_checked"])
            state = runner.run(
                cfg,
                self.root / name,
                launcher=launch,
                resume_baseline=source,
                resume_sha256=receipt,
            )
        self.assertEqual(state["status"], "failed", state)
        launch.assert_not_called()
        self.assertEqual(self.adapters, [])
        self.assertEqual(self.launched, [])

    def test_edited_timings_rejected_against_original_receipt_before_import(self):
        source = self.stopped()
        receipt = resume_digest(source)
        for number in (1, 2, 3):
            path = source / "jobs" / f"{number:05d}" / "result.json"
            saved = read(path)
            for row in saved["rows"]:
                row["latency_ms"] *= 2
            write(path, saved)
        self.assert_rejected(source, receipt=receipt)
        self.assert_rejected(source.with_suffix(".zip"), name="wrong-zip", receipt="0" * 64)
        with patch.object(
            runner, "inputs", return_value=self.runner_inputs(self.config, self.rows)
        ):
            self.assertEqual(
                runner.plan(self.config, resume_baseline=source)["diagnostic_code"],
                "resume_checksum_mismatch",
            )

    def test_directory_timeout_and_zip_keyboard_interrupt_resume_offline_and_search(self):
        for kind, error in (("directory", TimeoutError), ("zip", KeyboardInterrupt)):
            with self.subTest(source=kind, error=error.__name__):
                previous = "tools/benchmark.py"
                self.inventory[previous] = sha(ROOT / previous)
                source = self.stopped(kind, error)
                del self.inventory[previous]
                before = self.bytes_in(source)
                inherited = {
                    name: value
                    for name, value in before.items()
                    if name.startswith("jobs/")
                    and int(Path(name).parts[1]) < 16
                    and Path(name).name in ("job.json", "result.json")
                }
                archive = source.with_suffix(".zip")
                archive_bytes = archive.read_bytes()
                resume_source = source
                if kind == "zip":
                    shutil.rmtree(source)
                    resume_source = archive
                target, summary = self.resume(resume_source, kind + "-resumed")
                self.assertEqual(
                    read(target / "resume/sources.input.json"),
                    {previous: (ROOT / previous).read_text()},
                )
                self.assertEqual(
                    {name: (target / name).read_bytes() for name in inherited}, inherited
                )
                self.assertEqual(archive.read_bytes(), archive_bytes)
                if source.exists():
                    self.assertEqual(self.bytes_in(source), before)
                    shutil.rmtree(source)
                archive.unlink()
                self.assertFalse(source.exists())
                self.assertFalse(archive.exists())
                resumed_zip = target.with_suffix(".zip")
                shutil.rmtree(target)
                with (
                    patch.object(
                        runner, "inputs", side_effect=AssertionError("Offline corpus access")
                    ),
                    patch.object(
                        evidence,
                        "source_inventory",
                        side_effect=AssertionError("Offline live sources"),
                    ),
                ):
                    self.assertEqual(report.build(resumed_zip, save=False), summary)
                    result = report.table([resumed_zip], self.root / (kind + "-table.json"))
                self.assertEqual((result["rows"], result["omitted"]), (1, 0))
                row = next(iter(result["groups"].values()))["runs"][0]
                self.assert_resume(row["resume"])
                cfg = self.grid("search")
                cfg["batch_sizes_by_bucket"]["custom"] = [2, 3, 4]
                cfg["baseline_ref"] = str(resumed_zip)
                self.launched.clear()
                self.adapters.clear()
                self.duration = 600_000
                search, result = self.run_real(cfg, kind + "-search", self.rows)
                self.assertTrue(result["complete"], result["errors"])
                self.assertTrue(result["all_cells_faster"])
                self.assert_resume(result["reference_compatibility"]["resume"])
                self.assertEqual(len(self.adapters), 3)
                self.assertEqual(len(self.launched), 12)
                self.assertEqual({j["variant"] for j in self.launched}, {"candidate"})
                resumed_zip.unlink()
                search_zip = search.with_suffix(".zip")
                shutil.rmtree(search)
                self.assertEqual(report.build(search_zip, save=False), result)
                search_table = report.table([search_zip], self.root / (kind + "-search-table.json"))
                self.assertEqual((search_table["rows"], search_table["omitted"]), (1, 0))
                row = next(iter(search_table["groups"].values()))["runs"][0]
                self.assert_resume(row["reference_compatibility"]["resume"])
                self.duration = 1_000_000

    def test_failed_prefix_cannot_be_skipped_to_reuse_later_passed_cells(self):
        source = self.stopped()
        state = read(source / "status.json")
        state["stages"][0]["status"] = "failed"
        write(source / "status.json", state)
        path = source / "jobs/00000/result.json"
        write(path, dict(read(path), status="failed", error_type="RuntimeError"))
        self.assert_rejected(source)

    def test_invalid_ledger_rejected_before_launch(self):
        source = self.stopped()
        original = read(source / "status.json")
        for mutation in ("missing", "wrong_path", "wrong_stage", "false_pass"):
            with self.subTest(mutation=mutation):
                state = deepcopy(original)
                if mutation == "missing":
                    state.pop("stages")
                elif mutation == "wrong_path":
                    state["stages"][0]["path"] = "jobs/00001"
                elif mutation == "wrong_stage":
                    state["stages"][0]["stage"] = "latency"
                else:
                    state["stages"][18]["status"] = "passed"
                write(source / "status.json", state)
                self.assert_rejected(source, name=mutation)

    def test_configuration_corpus_and_input_mismatch_rejected(self):
        source = self.stopped()
        for mutation in ("seed", "baseline", "grid", "corpus", "inputs"):
            with self.subTest(mutation=mutation):
                cfg, rows = deepcopy(self.config), deepcopy(self.rows)
                if mutation == "seed":
                    cfg["seed"] += 1
                elif mutation == "baseline":
                    cfg["baseline"]["scoring"]["threshold"] = 0.9
                elif mutation == "grid":
                    cfg["batch_sizes_by_bucket"]["custom"] = [2, 3, 5]
                elif mutation == "corpus":
                    cfg["data"]["manifest_sha256"] = "d" * 64
                else:
                    rows[0]["index"]["input_sha256"] = "e" * 64
                self.assert_rejected(source, cfg, rows, mutation)

    def test_measurement_source_mismatch_rejected(self):
        source = self.stopped()
        changed = {name: "0" * 64 for name in self.inventory}
        with (
            patch.object(runner, "source_inventory", return_value=changed),
            patch.object(evidence, "source_inventory", return_value=changed),
        ):
            self.assert_rejected(source)

    def test_runtime_mismatch_rejected_before_model_worker(self):
        source = self.stopped()
        calls = []

        def changed_runtime(args, log, timeout):
            args = [str(a) for a in args]
            calls.append(args)
            self.assertIn("_runtime_v4", args)
            self.launcher(args, log, timeout)
            write(args[args.index("--output") + 1], dict(fixture.RUNTIME, driver="different"))

        with patch.object(
            runner, "inputs", return_value=self.runner_inputs(self.config, self.rows)
        ):
            state = runner.run(
                self.config,
                self.root / "runtime-mismatch",
                launcher=changed_runtime,
                resume_baseline=source,
                resume_sha256=resume_digest(source),
            )
        self.assertEqual(state["status"], "failed", state)
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.adapters, [])
        self.assertEqual(self.launched, [])

    def test_only_full_v6_baseline_sources_and_targets_are_eligible(self):
        source = self.stopped()
        for mode, pilot in (
            ("baseline", True),
            ("search", False),
            ("confirm", False),
            ("smoke", False),
            ("quality", False),
        ):
            with self.subTest(mode=mode, pilot=pilot):
                cfg = self.cfg(mode, pilot=pilot)
                if mode != "quality":
                    cfg["batch_sizes_by_bucket"]["custom"] = [2, 3, 4]
                self.assert_rejected(source, cfg, name=mode + "-ineligible")
        snapshot = source / "resolved_run.json"
        original = read(snapshot)
        for mutation in ("v5", "pilot", "search"):
            with self.subTest(source=mutation):
                value = deepcopy(original)
                if mutation == "v5":
                    value["result_version"] = 5
                    value.pop("acceptance_version")
                elif mutation == "pilot":
                    value["config"]["pilot"] = True
                else:
                    value["config"] = self.cfg("search", pilot=False)
                write(snapshot, value)
                state = read(source / "status.json")
                state["resolved_sha256"] = fixture.sha(snapshot)
                write(source / "status.json", state)
                self.assert_rejected(source, name="source-" + mutation)

    def test_inherited_result_identity_tampering_rejected_before_resume(self):
        source = self.stopped()
        path = source / "jobs/00001/result.json"
        write(path, dict(read(path), resolved_sha256="0" * 64))
        self.assert_rejected(source)

    def test_inherited_result_tampering_including_finite_latency_never_passes_offline(self):
        source = self.stopped()
        target, _ = self.resume(source)
        shutil.rmtree(source)
        source.with_suffix(".zip").unlink()
        path = target / "jobs/00001/result.json"
        original = read(path)
        for mutation in ("extra_field", "latency"):
            with self.subTest(mutation=mutation):
                value = deepcopy(original)
                if mutation == "extra_field":
                    value["forged"] = True
                else:
                    value["rows"][0]["latency_ms"] *= 0.5
                    self.assertGreater(value["rows"][0]["latency_ms"], 0)
                write(path, value)
                result = report.build(target, save=False)
                self.assertFalse(result["complete"], result)
                self.assertNotEqual(result["status"], "baseline_complete")
                result = report.table([target], self.root / (mutation + "-table.json"))
                self.assertEqual((result["rows"], result["omitted"]), (0, 1))
