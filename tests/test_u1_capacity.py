"""CPU execution through the real lifecycle, ledger, reference and offline report."""
import itertools
import shutil
from unittest.mock import Mock, patch
import zipfile

import pytest
import test_u1_v4_execution as fixture

from u1_benchmark import v4_evidence, v4_runner
from u1_benchmark.core import read, sha, write
from u1_benchmark.v4_report import build, table


class OutOfMemoryError(RuntimeError):
    pass


def fail(*args):
    raise OutOfMemoryError("CUDA out of memory")


class CapacityTests(fixture.Fixture):
    run_real = fixture.RealReportRunnerTests.run_real

    def setUp(self):
        super().setUp()
        self.torch.cuda.OutOfMemoryError = OutOfMemoryError
        self.duration = 1000000
        clock = itertools.count(1)
        self.enterContext(patch.object(fixture.worker.time, "perf_counter_ns",
                                       side_effect=lambda: self.duration * next(clock)))
        self.rows = fixture.input_rows(400)

    def grid(self, mode):
        cfg = self.cfg(mode, pilot=False)
        cfg["batch_sizes_by_bucket"]["custom"] = [3, 4]
        return cfg

    @staticmethod
    def limit(adapter):
        original = adapter.request_batch

        def gated(batch):
            return fail() if len(batch) == 4 else original(batch)
        adapter.request_batch = gated

    def test_oom_precision_must_match_in_either_order(self):
        for failed_size, drift in itertools.product((3, 4), (False, True)):
            with self.subTest(failed_size=failed_size, drift=drift):
                self.adapters.clear()

                def hook(adapter):
                    if (3, 4)[len(self.adapters)] == failed_size:
                        if drift:
                            adapter.metadata["precision"].update(
                                autocast_enabled=True, autocast_dtype="float16")
                        adapter.request_batch = fail

                self.adapter_hook = hook
                target, report = self.run_real(
                    self.grid("baseline"), f"oom-{failed_size}-{drift}", self.rows)
                failed = [read(p) for p in (target / "jobs").glob("*/result.json")]
                self.assertEqual([r["job"]["batch_size"] for r in failed if r["status"] == "oom"],
                                 [failed_size])
                for source in (target, target.with_suffix(".zip")):
                    if drift:
                        self.assertIn("worker_precision_mismatch", report["errors"])
                        with self.assertRaises(v4_evidence.ReferenceMismatch):
                            v4_evidence.read_reference(source)
                    else:
                        self.assertEqual(report["status"], "baseline_partial_oom")
                        reference = v4_evidence.read_reference(source)
                        self.assertEqual(reference["excluded_cells"], [f"custom/{failed_size}"])

    def test_search_only_schedules_available_cells_and_is_autonomous(self):
        from guardrail_tuner.u1_bridge import offline_report

        self.adapter_hook = self.limit
        base, result = self.run_real(self.grid("baseline"), "base", self.rows)
        self.assertEqual(result["status"], "baseline_partial_oom", result["errors"])
        self.assertEqual(result["excluded_cells"], ["custom/4"])
        failures = result["cells"]["custom/4"]["failures"]
        self.assertTrue(failures[0]["operation"])
        self.assertFalse(result["complete"])
        self.assertEqual(offline_report(base)["status"], "baseline_partial_oom")
        state = read(base / "status.json")
        write(base / "status.json", dict(state, status="incomplete"))
        with self.assertRaisesRegex(ValueError, "Stage status differs"):
            offline_report(base)
        write(base / "status.json", state)
        self.assertEqual(table([base], self.root / "baseline-table.json")["rows"], 1)
        cfg = self.grid("search")
        cfg["baseline_ref"] = str(base.with_suffix(".zip"))
        shutil.rmtree(base)
        self.launched.clear()
        self.adapters.clear()
        self.duration = 600000
        with patch.object(v4_runner, "inputs", return_value=self.runner_inputs(cfg, self.rows)):
            plan = v4_runner.plan(dict(cfg, profile_trace=True))
        self.assertEqual((plan["model_loads"], plan["profile_workers"], plan["latency_stages"]), (2, 1, 3))
        target, result = self.run_real(cfg, "search", self.rows)
        self.assertEqual([(j["variant"], j["batch_size"]) for j in self.launched], [("candidate", 3)] * 4)
        self.assertEqual(len(self.adapters), 1)
        self.assertEqual(result["status"], "partial_oom", result["errors"])
        self.assertEqual(result["cells"]["custom/4"]["failures"], failures)
        self.assertEqual(result["cells"]["custom/4"]["origin"], "reference")
        self.assertTrue(result["all_available_cells_faster"])
        self.assertFalse(result["all_cells_faster"])
        base.with_suffix(".zip").unlink()
        archive = target.with_suffix(".zip")
        shutil.rmtree(target)
        self.assertEqual(build(archive, save=False), result)
        self.assertEqual(table([archive], self.root / "table.json")["rows"], 1)

    def test_metadata_compares_identity_not_bucket_specific_redaction(self):
        indexer = fixture.CPUAdapter(fixture.variant(), ".")
        cfg = self.cfg("smoke", pilot=False)
        cfg["buckets"] = {"B1": {"min": 1, "max": 12}, "B2": {"min": 13, "max": 512}}
        cfg["batch_sizes_by_bucket"] = {"B1": [1], "B2": [1]}
        data = {"B1": fixture.input_rows(), "B2": fixture.input_rows()}
        for row in data["B2"]:
            row["messages"][0]["content"] += " more text" * 7
            row["id"] = "long-" + row["id"]
            row["index"] = indexer.index(row["messages"])
        self.runner_inputs = lambda cfg, rows: (data, {"kind": "speed"}, v4_runner.input_indices(data))
        for word, drift in (("attention", False), ("native", False), ("attention", True)):
            with self.subTest(word=word, drift=drift):
                row = data["B1"][0]
                row["messages"][0]["content"] = word
                row["index"] = indexer.index(row["messages"])
                modes = iter(("native", "sdpa" if drift else "native"))
                self.adapter_hook = lambda adapter: adapter.metadata.update(attention=next(modes))
                _, report = self.run_real(cfg, f"{word}-{drift}", data)
                if drift:
                    self.assertIn("worker_fixed_metadata_mismatch", report["errors"])
                else:
                    self.assertEqual(report["status"], "preflight_passed", report["errors"])

    def test_mixed_rule_grid_only_counts_the_changed_cell(self):
        from guardrail_tuner.u1_bridge import display_report, offline_report

        def install(adapter):
            def proof(group):
                active = len(group) == 3
                return {"status": "passed", "team_rules": {
                    "requested": ["u4"], "evidence_version": 2,
                    "applied": ["u4"] if active else [],
                    "skipped": {} if active else {"u4": "not applicable"}}}
            adapter.prove_batch_backend = proof

        self.run_real(self.grid("baseline"), "reference", self.rows)
        self.adapter_hook = install
        self.duration = 600000
        target, report = self.run_real(self.grid("search"), "mixed", self.rows)
        self.assertEqual(report["status"], "inconclusive", report["errors"])
        self.assertTrue(report["complete"])
        self.assertEqual(report["cells"]["custom/3"]["status"], "reference_pass")
        for flag in ("all_cells_faster", "all_available_cells_faster",
                     "all_cells_meet_threshold", "all_available_cells_meet_threshold"):
            self.assertFalse(report[flag])
        archive = target.with_suffix(".zip")
        view = display_report(offline_report(archive), archive)
        self.assertEqual(view["passed_cells"], 1)
        self.assertEqual(view["cells"]["custom/4"]["status"], "no_changes")
        out = self.root / "table.json"
        table([archive], out)
        cell = next(iter(read(out)["groups"].values()))["runs"][0]["cells"]["custom/4"]
        self.assertEqual(cell["speed_status"], "not_applicable")
        self.assertFalse(cell["faster"])
        self.assertIn("candidate_ms", cell["p95"])
        state = read(target / "status.json")
        write(target / "status.json", dict(state, status="reference_pass"))
        self.assertEqual(offline_report(target)["status"], "inconclusive")
        self.assertEqual(table([target], out)["rows"], 1)
        write(target / "status.json", dict(state, status="rejected"))
        with self.assertRaisesRegex(ValueError, "Stage status differs"):
            offline_report(target)

    def test_private_rows_cannot_erase_noop_evidence(self):
        adapter = fixture.CPUAdapter(fixture.variant(), ".")
        for row, word in zip(self.rows, ("rule", "applied", "version", "scopes", "u4")):
            row["messages"][0]["content"] = word
            row["index"] = adapter.index(row["messages"])
        self.run_real(self.cfg(pilot=False), "reference", self.rows)

        def noop(adapter):
            adapter.metadata["backend_proof"]["team_rules"] = {
                "requested": ["u4"], "evidence_version": 2, "applied": [],
                "observed_scopes": [{"shape": [1, 3], "applied": []}],
                "skipped": {"u4": "no matching rule"}, "detail": "applied"}

        self.adapter_hook = noop
        self.duration = 600000
        target, result = self.run_real(self.cfg("search", pilot=False), "candidate", self.rows)
        self.assertEqual(result["status"], "no_changes", result["errors"])
        self.assertEqual(result["cells"]["custom/3"]["status"], "no_changes")
        self.assertFalse(result["all_cells_faster"])
        self.assertEqual(build(target.with_suffix(".zip"), save=False), result)
        proof = read(target / "jobs/00000/result.json")["backend_proof"]["team_rules"]
        self.assertEqual(proof["requested"], ["u4"])
        self.assertEqual(proof["observed_scopes"][0]["applied"], [])
        self.assertEqual(proof["detail"], "[redacted-input]")
        self.assertNotIn("no matching rule", str(proof))

    def test_conflicting_latency_proof_cannot_approve_noop(self):
        self.run_real(self.cfg(pilot=False), "reference", self.rows)

        def noop(adapter):
            adapter.metadata["backend_proof"]["team_rules"] = {
                "requested": ["u4"], "evidence_version": 2, "applied": [],
                "skipped": {"u4": "not applicable"}}

        self.adapter_hook = noop
        self.duration = 600000
        target, original = self.run_real(self.cfg("search", pilot=False), "candidate", self.rows)
        self.assertEqual(original["status"], "no_changes")
        self.assertEqual([p["stage"] for p in original["rule_evidence"]], ["preflight"])
        path = target / "jobs/00001/result.json"
        value = read(path)
        value["backend_proof"]["team_rules"]["applied"] = ["u4"]
        for status in ("passed", "failed"):
            value["backend_proof"]["status"] = status
            write(path, value)
            archive = shutil.make_archive(str(self.root / ("altered-" + status)), "zip", target)
            for source in (target, archive):
                report = build(source, save=False)
                self.assertFalse(report["complete"])
                self.assertIn("latency_backend_proof_mismatch", report["errors"])
                self.assertNotIn("rule_evidence", report)
                self.assertNotIn("optimization_status", report)

    def test_candidate_oom_is_regression(self):
        base, _ = self.run_real(self.grid("baseline"), "reference", self.rows)
        reference = v4_evidence.read_reference(base)
        cfg = dict(self.grid("search"), environment_lock={"path": "other.lock", "sha256": "a" * 64})
        with self.assertRaisesRegex(v4_evidence.ReferenceMismatch, "reference_environment_differs"):
            v4_evidence.check_reference(cfg, reference, {"fixture": "test"}, reference["resolved"]["input_indices"])
        self.adapter_hook = self.limit
        target, result = self.run_real(self.grid("search"), "candidate", self.rows)
        self.assertEqual(result["status"], "rejected", result["errors"])
        self.assertEqual(result["cells"]["custom/4"]["status"], "candidate_oom")
        self.assertEqual(result["excluded_cells"], [])
        self.assertTrue(base.exists())
        self.assertFalse(result["complete"])
        self.assertEqual(result["errors"], [])
        tabulated = table([target], self.root / "candidate-table.json")
        self.assertEqual((tabulated["rows"], tabulated["omitted"]), (1, 0))
        row = next(iter(tabulated["groups"].values()))["runs"][0]
        self.assertEqual(row["status"], "rejected")
        self.assertEqual(row["cells"]["custom/4"]["status"], "candidate_oom")

    def test_confirm_candidate_preflight_oom_blocks_only_dependent_workers(self):
        def hook(adapter):
            if adapter.spec["execution"]["runtime"] == "compile":
                self.limit(adapter)
        self.adapter_hook = hook
        target, report = self.run_real(self.grid("confirm"), "paired", self.rows)
        self.assertEqual(report["status"], "rejected", report["errors"])
        self.assertEqual(report["cells"]["custom/4"]["status"], "candidate_oom")
        self.assertTrue(report["cells"]["custom/3"]["complete"])
        self.assertEqual(len(self.adapters), 7)
        self.assertEqual(table([target], self.root / "paired-table.json")["rows"], 1)
        # The baseline ran before the candidate failed. Its copied latency
        # proof must still match, even on the partial-capacity replay path.
        path = next(p for p in (target / "jobs").glob("*/result.json")
                    if read(p)["job"]["stage"] == "latency" and read(p)["job"]["batch_size"] == 4
                    and read(p)["status"] == "passed")
        saved = read(path)
        write(path, dict(saved, backend_proof={"status": "failed", "team_rules": {"applied": ["u4"]}}))
        invalid = build(target, save=False)
        self.assertIn("latency_backend_proof_mismatch", invalid["cells"]["custom/4"]["errors"])
        self.assertNotIn("rule_evidence", invalid)
        write(path, saved)
        skipped = [p for p in (target / "jobs").glob("*/result.json")
                   if read(p).get("reason") == "preflight_oom"]
        self.assertEqual(len(skipped), 1)
        write(skipped[0], dict(read(skipped[0]), preflight_sha256="0" * 64))
        self.assertEqual(build(target, save=False)["cells"]["custom/4"]["status"], "incomplete")
        tabulated = table([target], self.root / "invalid-paired-table.json")
        self.assertEqual((tabulated["rows"], tabulated["omitted"]), (0, 1))

    def test_table_omits_integrity_errors_even_with_flips_in_another_cell(self):
        self.run_real(self.grid("baseline"), "reference", self.rows)

        def flip(adapter):
            original = adapter.request_batch
            adapter.request_batch = lambda batch: [dict(value, label="unsafe") for value in original(batch)]

        self.adapter_hook = flip
        target, result = self.run_real(self.grid("search"), "flips", self.rows)
        self.assertTrue(result["complete"], result["errors"])
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(table([target], self.root / "flips-table.json")["rows"], 1)
        path = next(p for p in (target / "jobs").glob("*/result.json")
                    if read(p)["job"]["stage"] == "latency" and read(p)["job"]["batch_size"] == 4)
        write(path, dict(read(path), resolved_sha256="0" * 64))
        result = build(target, save=False)
        self.assertFalse(result["complete"])
        self.assertEqual(result["status"], "rejected")
        self.assertTrue(result["errors"])
        self.assertTrue(result["cells"]["custom/3"]["complete"])
        self.assertEqual(result["cells"]["custom/3"]["verdict_status"], "changed")
        self.assertEqual(result["cells"]["custom/4"]["status"], "incomplete")
        archive = self.root / "tampered-flips.zip"
        with zipfile.ZipFile(target.with_suffix(".zip")) as original, zipfile.ZipFile(archive, "w") as copied:
            for entry in original.infolist():
                name = str(path.relative_to(target))
                copied.writestr(entry, path.read_bytes() if entry.filename == name else original.read(entry))
        for source in (target, archive):
            with self.subTest(source=source.name):
                tabulated = table([source], self.root / (source.name + "-table.json"))
                self.assertEqual((tabulated["rows"], tabulated["omitted"]), (0, 1))
                self.assertEqual(tabulated["groups"], {})
                self.assertTrue(tabulated["rejected"][0]["errors"])

    def test_table_preserves_verdict_regression_with_proven_baseline_oom(self):
        self.adapter_hook = self.limit
        self.run_real(self.grid("baseline"), "reference", self.rows)

        def flip(adapter):
            original = adapter.request_batch
            adapter.request_batch = lambda batch: [dict(value, label="unsafe") for value in original(batch)]

        self.adapter_hook = flip
        target, result = self.run_real(self.grid("search"), "partial-flips", self.rows)
        self.assertFalse(result["complete"])
        self.assertEqual(result["status"], "rejected", result["errors"])
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["cells"]["custom/3"]["verdict_status"], "changed")
        self.assertEqual(result["cells"]["custom/4"]["status"], "unsupported_oom")
        tabulated = table([target], self.root / "partial-flips-table.json")
        self.assertEqual((tabulated["rows"], tabulated["omitted"]), (1, 0))
        row = next(iter(tabulated["groups"].values()))["runs"][0]
        self.assertFalse(row["complete"])
        self.assertEqual(row["status"], "rejected")
        self.assertEqual(row["excluded_cells"], ["custom/4"])
        self.assertEqual(row["cells"]["custom/3"]["verdict_status"], "changed")

    def test_missing_reference_summary_rejected_before_plan_or_run(self):
        for partial in (False, True):
            with self.subTest(partial=partial):
                self.adapter_hook = self.limit if partial else None
                name = "partial" if partial else "full"
                base, result = self.run_real(self.grid("baseline"), name, self.rows)
                self.assertEqual(result["status"], "baseline_partial_oom" if partial else "baseline_complete")
                v4_evidence.read_reference(base)
                (base / "summary.json").unlink()
                archive = self.root / (name + "-missing-summary.zip")
                with zipfile.ZipFile(base.with_suffix(".zip")) as original, zipfile.ZipFile(archive, "w") as copied:
                    for entry in original.infolist():
                        if entry.filename != "summary.json":
                            copied.writestr(entry, original.read(entry))
                self.adapters.clear()
                self.launched.clear()
                for source in (base, archive):
                    with self.subTest(source=source.name):
                        with self.assertRaises(v4_evidence.ReferenceMismatch):
                            v4_evidence.read_reference(source)
                        cfg = self.grid("search")
                        cfg["baseline_ref"] = str(source)
                        launch = Mock(side_effect=AssertionError("Missing reference summary must not launch"))
                        with patch.object(v4_runner, "inputs", return_value=self.runner_inputs(cfg, self.rows)):
                            plan = v4_runner.plan(cfg)
                            state = v4_runner.run(cfg, self.root / (source.name + "-search"), launcher=launch)
                        self.assertEqual(plan["status"], "not_ready", plan)
                        self.assertFalse(plan["gpu_checked"])
                        self.assertEqual(state["status"], "failed", state)
                        launch.assert_not_called()
                        self.assertEqual(self.adapters, [])
                        self.assertEqual(self.launched, [])

    def test_no_reference_if_all_cells_oom_or_ledger_tampered(self):
        self.adapter_hook = lambda a: setattr(a, "request_batch", fail)
        target, report = self.run_real(self.grid("baseline"), "zero", self.rows)
        self.assertFalse(report["complete"])
        self.assertEqual(report["coverage"]["available"], 0)
        with self.assertRaises(v4_evidence.ReferenceMismatch):
            v4_evidence.read_reference(target)
        state = read(target / "status.json")
        state["stages"][0].pop("controlled_exit")
        write(target / "status.json", state)
        self.assertEqual(build(target, save=False)["cells"]["custom/3"]["status"], "incomplete")

    def test_smoke_requires_typed_error_at_eligible_operation_and_clean_exit(self):
        self.adapter_hook = self.limit
        _, report = self.run_real(self.grid("smoke"), "control", self.rows)
        self.assertEqual(report["status"], "smoke_partial_oom", report["errors"])
        for field in ("prove_batch_backend", "close", "request_batch"):
            with self.subTest(field=field):
                def hook(adapter):
                    self.limit(adapter)
                    if field == "request_batch":
                        adapter.error = RuntimeError("CUDA out of memory")
                        adapter.fail_at = 1
                    else:
                        setattr(adapter, field, fail)
                self.adapter_hook = hook
                _, report = self.run_real(self.grid("smoke"), field, self.rows)
                self.assertNotEqual(report["status"], "smoke_partial_oom")

    def test_profile_oom_blocks_but_does_not_establish_capacity(self):
        with patch.object(fixture.worker, "profile", side_effect=fail):
            target, report = self.run_real(dict(self.grid("baseline"), profile_trace=True), "profile", self.rows)
        self.assertIn("profile_oom", report["errors"])
        self.assertFalse(report["excluded_cells"])
        with self.assertRaises(v4_evidence.ReferenceMismatch):
            v4_evidence.read_reference(target)

    def test_profile_oom_cannot_keep_speed_pass(self):
        self.run_real(self.cfg(pilot=False), "reference", self.rows)
        self.duration = 600000
        with patch.object(fixture.worker, "profile", side_effect=fail):
            cfg = dict(self.cfg("search", pilot=False), profile_trace=True)
            _, report = self.run_real(cfg, "profile", self.rows)
        self.assertIn("profile_oom", report["errors"])
        cell = report["cells"]["custom/3"]
        self.assertEqual(cell["speed_status"], "incomplete")
        self.assertIn("candidate_ms", cell["p95"])

    def test_process_death_after_checkpoint_cannot_grant_exclusion(self):
        self.adapter_hook = self.limit
        original = self.launcher

        def killed(args, log, timeout):
            original(args, log, timeout)
            if "_worker_v4" in args and self.launched[-1]["batch_size"] == 4:
                raise RuntimeError("killed")

        self.launcher = killed
        _, report = self.run_real(self.grid("smoke"), "killed", self.rows)
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["cells"]["custom/4"]["status"], "incomplete")
        self.assertFalse(report["excluded_cells"])


def test_custom_lock_binds_requested_and_installed_bytes(tmp_path):
    external = tmp_path / "env.json"
    write(external, {"fixture": 1})
    folder = tmp_path / "setup"
    write(folder / "profile.json", {"custom_lock": True})
    write(folder / "lock.json", read(external))
    write(folder / "status.json", {"status": "installed", "inventory_verified": True,
                                   "lock_sha256": sha(external)})
    cfg = {"environment": str(tmp_path)}
    with pytest.raises(ValueError):
        v4_evidence.check_requested_lock(cfg)
    cfg["environment_lock"] = {"path": str(external), "sha256": sha(external)}
    v4_evidence.check_requested_lock(cfg)
    write(folder / "lock.json", {"fixture": 2})
    with pytest.raises(ValueError):
        v4_evidence.check_requested_lock(cfg)
