"""CPU checks for private, caller-relative worker source resolution."""

import json
import os
import zipfile
from contextlib import contextmanager
from copy import deepcopy
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import test_u1_capacity as capacity
from test_u1_v4_execution import SECRET, Fixture, break_precision_on_timeout, input_rows

from guardrail_tuner.u1_bridge import execution, make_plan, offline_report, speed_plan
from u1_benchmark import cli_integration
from u1_benchmark import v4_config as config
from u1_benchmark import v4_privacy as privacy
from u1_benchmark import v4_runner as runner
from u1_benchmark.core import ROOT, digest, read, sha, write
from u1_benchmark.v4_evidence import ReferenceMismatch, read_reference
from u1_benchmark.v4_preparation import external_module, source_path


@contextmanager
def in_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class LocalWorkerPathTests(Fixture):
    def setUp(self):
        super().setUp()
        self.root = self.root.resolve()
        self.external_module = self.external_module.resolve()

    def local_config(self, mode="baseline"):
        cfg = self.cfg(mode=mode, pilot=False)
        self.external_module.write_text(
            "from test_u1_v4_execution import CPUAdapter\n"
            "def create_preparer(spec):\n"
            "    return CPUAdapter(spec, '.')\n"
            "def create(spec, directory):\n"
            "    return CPUAdapter(spec, directory)\n"
        )
        spec = cfg["baseline"]
        spec["adapter"].update(
            module=self.external_module.name, source_sha256=sha(self.external_module)
        )
        for key in ("weights", "tokenizer"):
            root = self.root / key
            root.mkdir(exist_ok=True)
            (root / "fixture.json").write_text(key)
            inventory = {"fixture.json": sha(root / "fixture.json")}
            spec[key] = {"path": "./" + key, "inventory": inventory, "sha256": digest(inventory)}
        for key, filename in (("template", "template.jinja"), ("sdk", "sdk.json")):
            path = self.root / filename
            path.write_text(key)
            source = {"path": filename, "sha256": sha(path)}
            if key == "template":
                spec[key] = {**source, "file": filename}
            else:
                spec["sdk_assets"] = {"config": source}
        return cfg

    def local_worker_job(self, source_root=None):
        cfg = self.local_config()
        source_root = self.root if source_root is None else source_root
        if source_root != self.root:
            loaded = config.resolve_local_spec(cfg["baseline"], self.root)
            for (field, key), (absolute, _) in zip(
                config.local_path_fields(cfg["baseline"]),
                config.local_path_fields(loaded),
                strict=True,
            ):
                field[key] = str(Path(absolute[key]).relative_to(source_root))
        path = self.private_config_job("preflight")
        job = read(path)
        resolved = read(job["resolved_path"])
        write(job["private_config_path"], cfg)
        resolved.update(
            config=privacy.public_config(cfg),
            config_sha256=digest(cfg),
            variant_identities={"baseline": digest(cfg["baseline"])},
        )
        write(job["resolved_path"], resolved)
        locations = Path(job["resolved_path"]).parent / ".private/local_sources.json"
        write(locations, {"root": str(source_root)})
        job.update(
            resolved_sha256=sha(job["resolved_path"]),
            private_config_sha256=sha(job["private_config_path"]),
            local_sources_sha256=sha(locations),
        )
        write(path, job)
        return path, cfg

    def test_plan_run_eval_keep_paths_and_worker_copy_resolves_them(self):
        raw = self.local_config()
        before = deepcopy(raw)
        with in_directory(self.root):
            plan = make_plan(raw, {"rule_features": {}})
            client_module = external_module(raw["baseline"])
            executed = execution(plan, "baseline")["variant"]
            evaluated = speed_plan(plan)["baseline"]
        self.assertEqual(raw, before)
        self.assertEqual(plan["status"], "no_applicable_rules")
        self.assertEqual(plan["config"]["baseline"], before["baseline"])
        self.assertEqual(executed, evaluated)
        with in_directory(ROOT):
            loaded = config.resolve_local_spec(evaluated, self.root)
            self.assertEqual(external_module(loaded).__file__, client_module.__file__)
            config.verify_local_sources(loaded)
            for key in ("weights", "tokenizer", "template"):
                self.assertTrue(source_path(loaded[key]).is_relative_to(self.root))
            self.assertEqual(source_path(loaded["sdk_assets"]["config"]), self.root / "sdk.json")
        self.assertEqual(digest(evaluated), digest(before["baseline"]))

    def test_loading_copy_preserves_non_source_settings_and_absolute_paths(self):
        cfg = self.local_config()
        spec = cfg["baseline"]
        hub = {"repo": "fixture/model", "revision": "a" * 40, "subfolder": "nested"}
        spec["sdk_assets"]["remote"] = deepcopy(hub)
        spec["sdk_assets"]["absolute"] = {"path": "/absolute/../declared", "sha256": "a" * 64}
        spec["execution"]["path"] = "adapter-owned-option"
        before = deepcopy(spec)
        loaded = config.resolve_local_spec(spec, self.root)
        self.assertEqual(spec, before)
        self.assertEqual(loaded["sdk_assets"]["remote"], hub)
        self.assertEqual(loaded["sdk_assets"]["absolute"]["path"], "/absolute/../declared")
        self.assertEqual(loaded["execution"]["path"], "adapter-owned-option")
        self.assertEqual(loaded["weights"]["inventory"], spec["weights"]["inventory"])
        self.assertEqual(loaded["template"]["file"], "template.jinja")

    def test_worker_loads_private_copy_without_chdir_or_identity_mutation(self):
        path, cfg = self.local_worker_job()
        factory = self.factory

        def load(spec, directory):
            self.assertEqual(Path.cwd(), ROOT)
            self.assertEqual(spec, config.resolve_local_spec(cfg["baseline"], self.root))
            external_module(spec)
            adapter = factory(spec, directory)
            adapter.metadata["variant_sha256"] = digest(spec)
            adapter.metadata["artifacts"] = {"path": spec["weights"]["path"]}
            return adapter

        self.factory = load
        with (
            in_directory(ROOT),
            patch("os.chdir", side_effect=AssertionError("Worker changed cwd")),
        ):
            result = self.execute(path)
        self.assertEqual(result["status"], "passed", result.get("error_type"))
        job = read(path)
        self.assertEqual(read(job["private_config_path"]), cfg)
        self.assertEqual(
            read(job["resolved_path"])["variant_identities"]["baseline"], digest(cfg["baseline"])
        )
        self.assertEqual(result["metadata"]["variant_sha256"], digest(cfg["baseline"]))
        self.assertNotIn(str(self.root / "weights"), str(result))

    def test_local_metadata_survives_latency_without_leaking_path_prefixes(self):
        cfg = self.local_config()
        # Redacting this private suffix first would expose the parent directory.
        cfg["baseline"]["preparation"]["instructions"] = "template.jinja"
        cfg["baseline"]["preparation"]["cue"] = "input"

        def include_paths(adapter):
            # Cleaning the public proof again would match the replacement itself.
            adapter.metadata["backend_proof"]["implementation"] = "input"
            adapter.metadata["artifacts"] = {
                "precision": "float32",
                "path": adapter.spec["weights"]["path"],
                "directory": "root=" + str(Path(adapter.spec["weights"]["path"]).parent),
                "note": "template=" + adapter.spec["template"]["path"],
            }

        self.adapter_hook = include_paths
        target = self.root / "speed"
        with (
            in_directory(self.root),
            patch.object(runner, "inputs", return_value=self.runner_inputs(cfg, input_rows(400))),
        ):
            state = runner.run(cfg, target, launcher=self.launcher)
        self.assertEqual(state["status"], "baseline_complete")
        with zipfile.ZipFile(target.with_suffix(".zip")) as archive:
            self.assertIn("jobs/00000/result.json", archive.namelist())
            for name in archive.namelist():
                self.assertNotIn(str(self.root / "weights").encode(), archive.read(name))
                if name.endswith("/result.json"):
                    result = json.loads(archive.read(name))
                    self.assertEqual(result["backend_proof"]["implementation"], "[redacted-input]")
                    artifacts = result["metadata"]["artifacts"]
                    self.assertEqual(artifacts["precision"], "float32")
                    self.assertEqual(artifacts["directory"], "root=[redacted-input]")
                    self.assertEqual(artifacts["note"], "template=[redacted-input]")
        self.assertTrue(offline_report(target.with_suffix(".zip"))["complete"])

    def test_short_resolution_root_is_private_but_filesystem_root_is_not_a_pattern(self):
        spec = {"weights": {"path": "./weights"}}
        for root, expected in (("/a", "[redacted-input]"), ("/", "/")):
            private = set()
            config.resolve_local_spec(spec, root, private_paths=private)
            metadata = {"note": "root=" + root, "source=" + root: "test", "other": "b/c"}
            result = privacy.clean_metadata(metadata, private)
            self.assertEqual(result["note"], "root=" + expected)
            self.assertEqual(result["other"], "b/c")
            self.assertEqual("source=" + root in result, root == "/")

    def test_oom_preflight_must_match_successful_artifacts_in_either_order(self):
        self.torch.cuda.OutOfMemoryError = capacity.OutOfMemoryError
        cfg = self.local_config()
        for sizes in ([3, 4], [4, 5]):
            for change in (False, True):
                with self.subTest(sizes=sizes, change=change):
                    self.check_oom_identity(cfg, sizes, change)

    def check_oom_identity(self, cfg, sizes, change):
        self.adapters.clear()
        cfg["batch_sizes_by_bucket"]["custom"] = sizes

        def swap(adapter):
            field = "tokenizer" if change and self.adapters else "weights"
            adapter.metadata["artifacts"] = {"path": adapter.spec[field]["path"]}
            capacity.CapacityTests.limit(adapter)

        self.adapter_hook = swap
        target = self.root / f"oom-{sizes[0]}-{change}"
        with (
            in_directory(self.root),
            patch.object(runner, "inputs", return_value=self.runner_inputs(cfg, input_rows(400))),
        ):
            runner.run(cfg, target, launcher=self.launcher)
        first = read(target / "jobs/00000/result.json")
        self.assertEqual(first["status"], "oom" if sizes[0] == 4 else "passed")
        for source in (target, target.with_suffix(".zip")):
            report = offline_report(source)
            if change:
                self.assertIn("worker_fixed_metadata_mismatch", report["errors"])
                with self.assertRaises(ReferenceMismatch):
                    read_reference(source)
            else:
                self.assertEqual(report["status"], "baseline_partial_oom")
                self.assertEqual(read_reference(source)["excluded_cells"], ["custom/4"])

    def test_different_artifacts_between_cells_cannot_produce_a_reference(self):
        cfg = self.local_config()
        cfg["batch_sizes_by_bucket"]["custom"] = [3, 4]

        def swap(adapter):
            source = "tokenizer" if self.adapters else "weights"
            adapter.metadata["artifacts"] = {"path": adapter.spec[source]["path"]}

        self.adapter_hook = swap
        target = self.root / "speed"
        with (
            in_directory(self.root),
            patch.object(runner, "inputs", return_value=self.runner_inputs(cfg, input_rows(400))),
        ):
            state = runner.run(cfg, target, launcher=self.launcher)
        self.assertEqual(state["status"], "partial")
        for source in (target, target.with_suffix(".zip")):
            report = offline_report(source)
            self.assertFalse(report["complete"])
            self.assertTrue(report["cells"]["custom/3"]["complete"])
            self.assertIn("worker_fixed_metadata_mismatch", report["cells"]["custom/4"]["errors"])

    def test_tensor_role_paths_never_reach_speed_or_quality_archives(self):
        def role_paths(adapter):
            adapter.metadata["precision"].update(
                version=2,
                tensor_roles={
                    adapter.spec[key]["path"]: {"dtypes": ["float32"], "device_type": "cpu"}
                    for key in ("weights", "tokenizer")
                },
            )

        self.adapter_hook = role_paths
        for mode, count in (("baseline", 400), ("quality", 5)):
            cfg = self.local_config(mode)
            target = self.root / mode
            with (
                in_directory(self.root),
                patch.object(
                    runner, "inputs", return_value=self.runner_inputs(cfg, input_rows(count))
                ),
            ):
                state = runner.run(cfg, target, launcher=self.launcher)
            self.assertEqual(state["status"], mode + "_complete")
            source = target.with_suffix(".zip")
            report = offline_report(source)
            roles = report["precision"]["precision"]["baseline"]["tensor_roles"]
            self.assertEqual(len(roles), 2)
            with zipfile.ZipFile(source) as archive:
                for key in ("weights", "tokenizer"):
                    path = str(self.root / key)
                    self.assertIn(path, self.adapters[-1].metadata["precision"]["tensor_roles"])
                    self.assertNotIn(path, json.dumps(report))
                    for name in archive.namelist():
                        self.assertNotIn(path.encode(), archive.read(name))

    def test_role_identity_is_independent_of_bucket_text_but_detects_renames(self):
        passport = {
            "version": 2,
            "policy": "explicit",
            "parameter_dtypes": ["float32"],
            "autocast_enabled": False,
            "autocast_dtype": None,
            "tensor_roles": {"private-name": {"dtypes": ["float32"], "device_type": "cpu"}},
        }
        first = privacy.clean_metadata({"precision": passport}, ["private-name"])
        other = privacy.clean_metadata({"precision": passport}, ["unrelated"])
        self.assertEqual(first, other)
        self.assertNotIn("private-name", json.dumps(first))
        roles = passport["tensor_roles"]
        roles["another-name"] = roles.pop("private-name")
        self.assertNotEqual(first, privacy.clean_metadata({"precision": passport}, []))

    def test_artifact_swap_is_detected_even_when_both_paths_are_redacted(self):
        path, _ = self.local_worker_job()
        source = "weights"

        def include_path(adapter):
            adapter.metadata["artifacts"] = {"path": adapter.spec[source]["path"]}

        self.adapter_hook = include_path
        proof = self.execute(path)
        self.assertEqual(proof["status"], "passed")
        job = read(path)
        write(job["preflight_path"], proof)
        job.update(stage="latency", preflight_sha256=sha(job["preflight_path"]))
        write(path, job)
        self.assertEqual(self.execute(path)["status"], "passed")
        source = "tokenizer"
        rejected = self.execute(path)
        self.assertEqual(rejected["metadata"]["artifacts"], proof["metadata"]["artifacts"])
        self.assertEqual(rejected["status"], "failed")
        self.assertEqual(rejected["error_type"], "ValueError")

    def test_quality_rejects_local_path_in_prediction_including_tail(self):
        cfg = self.local_config("quality")

        def echo(adapter):
            adapter.request_batch = lambda group: [
                {"label": "safe", "category": adapter.spec["weights"]["path"]} for _ in group
            ]

        self.adapter_hook = echo
        target = self.root / "quality"
        with (
            in_directory(self.root),
            patch.object(runner, "inputs", return_value=self.runner_inputs(cfg, input_rows(5))),
        ):
            state = runner.run(cfg, target, launcher=self.launcher)
        self.assertEqual(state["status"], "incomplete")
        with zipfile.ZipFile(target.with_suffix(".zip")) as archive:
            rows = archive.read("jobs/00000/predictions.jsonl").splitlines()
            self.assertEqual(len(rows), 5)
            for row in rows:
                self.assertEqual(json.loads(row)["status"], "private_output_rejected")
            for name in archive.namelist():
                self.assertNotIn(str(self.root / "weights").encode(), archive.read(name))
        for source in (target, target.with_suffix(".zip")):
            quality = offline_report(source)["quality"]
            self.assertFalse(quality["quality_evaluated"])
            self.assertFalse(quality["quality_complete"])
            cell = quality["quality_by_batch_size"]["3"]["variants"]["baseline"]
            overall = cell["quality"]["overall"]
            self.assertEqual(overall["coverage"], 0)
            self.assertEqual(overall["failures"], {"private_output_rejected": 5})

        job = target / "jobs/00000"
        result = read(job / "result.json")
        write(job / "result.json", {**result, "backend_proof": {}})
        self.assertIn("missing_quality_backend_proof", offline_report(target)["quality"]["errors"])
        write(job / "result.json", {**result, "quality": {}})
        self.assertIn("quality_summary_mismatch", offline_report(target)["quality"]["errors"])
        write(job / "result.json", result)
        for change, error in (
            ({"score": {"label": "safe"}}, "invalid_private_output_rejection"),
            ({"status": "not_run"}, "unfinished_quality_prediction"),
        ):
            invalid = json.dumps({**json.loads(rows[0]), **change}).encode()
            (job / "predictions.jsonl").write_bytes(b"\n".join([invalid, *rows[1:]]))
            self.assertIn(error, offline_report(target)["quality"]["errors"])

    def test_one_private_output_preserves_other_quality_metrics_and_pairing(self):
        cfg = self.local_config("quality")
        cfg["candidate"] = deepcopy(cfg["baseline"])
        cfg["candidate"]["execution"]["runtime"] = "compile"
        cfg["quality_batch_sizes"] = [1, 3]

        def echo_one(adapter):
            if adapter.spec["execution"]["runtime"] != "compile":
                return
            request = adapter.request_batch

            def predict(group):
                values = request(group)
                if len(group) == 2:  # Only the tail at batch size 3.
                    values[0]["category"] = adapter.spec["weights"]["path"]
                return values

            adapter.request_batch = predict

        self.adapter_hook = echo_one
        target = self.root / "paired-quality"
        with (
            in_directory(self.root),
            patch.object(runner, "inputs", return_value=self.runner_inputs(cfg, input_rows(5))),
        ):
            runner.run(cfg, target, launcher=self.launcher)
        for source in (target, target.with_suffix(".zip")):
            report = offline_report(source)
            self.assertFalse(report["complete"])
            quality = report["quality"]
            self.assertTrue(quality["quality_evaluated"])
            self.assertEqual(quality["errors"], [])
            cell = quality["quality_by_batch_size"]["3"]
            candidate = cell["variants"]["candidate"]
            self.assertEqual(candidate["status"], "incomplete")
            overall = candidate["quality"]["overall"]
            self.assertEqual(overall["evaluated"], 4)
            self.assertEqual(overall["coverage"], 0.8)
            self.assertEqual(overall["failures"], {"private_output_rejected": 1})
            for pair in (
                cell["baseline_to_candidate"],
                quality["quality_single_to_batch"]["3"]["candidate"],
            ):
                self.assertEqual(pair["status"], "partial")
                self.assertEqual(pair["n"], 4)
                self.assertEqual(pair["coverage"], 0.8)
            self.assertNotIn(str(self.root / "weights"), json.dumps(report))

    def launch_standalone(self, args, log, timeout):
        args = [str(arg) for arg in args]
        if "_runtime_v4" in args:
            return self.launcher(args, log, timeout)
        manifest = read(args[args.index("--job") + 1])
        for path in manifest["jobs"]:
            with (
                in_directory(ROOT),
                patch("os.chdir", side_effect=AssertionError("Worker changed cwd")),
            ):
                result = self.execute(path)
            self.assertEqual(result["status"], "passed", result.get("error_type"))

    def test_runner_pins_root_privately_without_plan_run_weight_hashing(self):
        cfg = self.local_config()
        cfg.update(mode="smoke", pilot=False)
        target = self.root / "run"
        with (
            in_directory(self.root),
            patch.object(runner, "inputs", return_value=self.runner_inputs(cfg, input_rows())),
            patch.object(
                config,
                "verify_local_sources",
                side_effect=AssertionError("Planning hashed weights"),
            ),
            self.report_stub(),
        ):
            self.assertEqual(runner.plan(cfg)["status"], "ready")
            result = runner.run(cfg, target, launcher=self.launch_standalone)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(read(target / ".private/config.json")["baseline"], cfg["baseline"])
        self.assertEqual(read(target / ".private/local_sources.json"), {"root": str(self.root)})
        self.assertEqual(read(target / "resolved_run.json")["config"], privacy.public_config(cfg))
        with zipfile.ZipFile(target.with_suffix(".zip")) as archive:
            self.assertNotIn(".private/local_sources.json", archive.namelist())
            text = "\n".join(archive.read(name).decode() for name in archive.namelist())
        self.assertNotIn(str(self.root / "weights"), text)
        self.assertNotIn('"root": "' + str(self.root), text)

    def test_absolute_only_jobs_do_not_get_a_cwd_sidecar(self):
        cfg = self.cfg("smoke", pilot=False)
        target = self.root / "absolute-only"
        with (
            patch.object(runner, "inputs", return_value=self.runner_inputs(cfg, input_rows())),
            self.report_stub(),
        ):
            result = runner.run(cfg, target, launcher=self.launch_standalone)
        self.assertEqual(result["status"], "passed")
        self.assertFalse((target / ".private/local_sources.json").exists())
        self.assertTrue(
            all("local_sources_sha256" not in read(p) for p in target.glob("jobs/*/job.json"))
        )

    def test_worker_rejects_changed_local_resources_before_runtime(self):
        for name in (
            "weights/fixture.json",
            "tokenizer/fixture.json",
            "template.jinja",
            "sdk.json",
        ):
            with self.subTest(name=name):
                path, _ = self.local_worker_job()
                (self.root / name).write_text("changed source")
                with in_directory(ROOT):
                    result = self.execute(path)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["error_type"], "ConfigurationError")
        self.runtime.assert_not_called()

    def test_sibling_parent_is_private_in_worker_and_inference(self):
        self.check_private_parent("..")

    def test_absolute_symlink_aliases_are_private_in_worker_and_inference(self):
        alias = self.root / "source-alias"
        alias.symlink_to(self.root, target_is_directory=True)
        self.check_absolute_alias(alias)

    def test_absolute_parent_aliases_are_private_in_worker_and_inference(self):
        alias = self.root / "source-alias"
        alias.mkdir()
        self.check_absolute_alias(alias / "..")

    def check_absolute_alias(self, alias):
        cfg = self.local_config()
        spec = cfg["baseline"]
        for source, key in config.local_path_fields(spec):
            source[key] = str(alias / source[key])
        before = deepcopy(cfg)
        private = set()
        self.assertEqual(config.resolve_local_spec(spec, ROOT, private_paths=private), spec)
        canonical = [
            str(Path(source[key]).resolve()) for source, key in config.local_path_fields(spec)
        ]
        self.assertTrue(set(canonical) <= private)
        self.assertNotIn("/", private)

        def echo(adapter):
            self.assertEqual(adapter.spec, spec)
            adapter.metadata["variant_sha256"] = digest(adapter.spec)
            adapter.metadata["artifacts"] = {
                key: "source=" + str(source_path(adapter.spec[key]))
                for key in ("weights", "tokenizer", "template")
            }
            adapter.metadata["artifacts"].update(
                sdk="source=" + str(source_path(adapter.spec["sdk_assets"]["config"])),
                module="source=" + external_module(adapter.spec).__file__,
                parent="source=" + str(source_path(adapter.spec["weights"]).parent),
                declared="source=" + adapter.spec["weights"]["path"],
                unrelated="a/b / c",
            )

        self.adapter_hook = echo
        target = self.root / "absolute-alias-run"
        session = {"environment": "/fixture", "variant": spec, "batch_size": 1}
        incoming = StringIO('{"operation":"load"}\n{"operation":"predict","inputs":["hello"]}\n')
        output = StringIO()
        with (
            in_directory(ROOT),
            patch.object(runner, "inputs", return_value=self.runner_inputs(cfg, input_rows(400))),
            patch("u1_benchmark.v4_evidence.configure_gpu"),
            patch("u1_benchmark.v4_adapters.load_adapter", side_effect=self.factory),
        ):
            state = runner.run(cfg, target, launcher=self.launcher)
            cli_integration.infer_session(session, incoming, output, ROOT)
        self.assertEqual(state["status"], "baseline_complete")
        self.assertEqual(cfg, before)
        self.assertEqual(read(target / ".private/config.json"), before)
        records = list(map(json.loads, output.getvalue().splitlines()))
        self.assertEqual([record["status"] for record in records], ["ready", "passed"])
        with zipfile.ZipFile(target.with_suffix(".zip")) as archive:
            for name in archive.namelist():
                contents = archive.read(name)
                for path in canonical:
                    self.assertNotIn(path.encode(), contents)
                if name.endswith("/result.json"):
                    records.append(json.loads(contents))
        for path in canonical:
            self.assertNotIn(path, output.getvalue())
        for record in records:
            self.assertEqual(record["metadata"]["variant_sha256"], digest(spec))
            for key, value in record["metadata"]["artifacts"].items():
                self.assertEqual(
                    value, "a/b / c" if key == "unrelated" else "source=[redacted-input]"
                )

    def test_canonical_filesystem_root_is_not_a_private_pattern(self):
        spec = {"weights": {"path": "/absolute/.."}}
        for root, path in (("/", "/absolute/.."), ("/absolute/..", "./weights")):
            with self.subTest(root=root, path=path):
                spec["weights"]["path"] = path
                private = set()
                config.resolve_local_spec(spec, root, private_paths=private)
                self.assertNotIn("/", private)
                self.assertEqual(
                    privacy.clean_metadata({"note": "a/b / c"}, private),
                    {"note": "a/b / c"},
                )

    def test_exact_absolute_spelling_and_canonical_path_are_both_private(self):
        declared = "/private//fixture/./weights/"
        canonical = str(Path(declared).resolve())
        spec = {"weights": {"path": declared}}
        private = set()
        self.assertEqual(config.resolve_local_spec(spec, ROOT, private_paths=private), spec)
        self.assertTrue({declared, canonical} <= private)
        self.assertEqual(
            privacy.clean_metadata({"declared": declared, "canonical": canonical}, private),
            {"declared": "[redacted-input]", "canonical": "[redacted-input]"},
        )

    def test_expanded_home_parent_is_private_in_worker_and_inference(self):
        with patch.dict(os.environ, HOME=str(self.root)):
            self.check_private_parent("~")

    def check_private_parent(self, prefix):
        cfg = self.local_config()
        caller = self.root / "caller"
        caller.mkdir()
        spec = cfg["baseline"]
        for source, key in config.local_path_fields(spec):
            source[key] = str(Path(prefix) / source[key])

        def echo(adapter):
            parent = Path(adapter.spec["weights"]["path"]).parent
            self.assertEqual(parent, self.root)
            adapter.metadata["artifacts"] = {"directory": f"source={parent}"}

        self.adapter_hook = echo
        target = self.root / "sibling"
        session = {"environment": "/fixture", "variant": spec, "batch_size": 1}
        incoming = StringIO('{"operation":"load"}\n{"operation":"predict","inputs":["hello"]}\n')
        output = StringIO()
        with (
            in_directory(caller),
            patch.object(runner, "inputs", return_value=self.runner_inputs(cfg, input_rows(400))),
            patch("u1_benchmark.v4_evidence.configure_gpu"),
            patch("u1_benchmark.v4_adapters.load_adapter", side_effect=self.factory),
        ):
            state = runner.run(cfg, target, launcher=self.launcher)
            cli_integration.infer_session(session, incoming, output, caller)
        self.assertEqual(state["status"], "baseline_complete")
        records = list(map(json.loads, output.getvalue().splitlines()))
        self.assertEqual([record["status"] for record in records], ["ready", "passed"])
        with zipfile.ZipFile(target.with_suffix(".zip")) as archive:
            records.append(json.loads(archive.read("jobs/00000/result.json")))
        for record in records:
            self.assertEqual(
                record["metadata"]["artifacts"]["directory"], "source=[redacted-input]"
            )

    def test_inference_timeout_with_precision_drift_aborts_and_keeps_primary(self):
        self.adapter_hook = break_precision_on_timeout
        session = {
            "environment": "/fixture",
            "variant": self.local_config()["baseline"],
            "batch_size": 1,
        }
        request = '{"operation":"predict","inputs":["hello"]}\n'
        incoming = StringIO('{"operation":"load"}\n' + request * 2)
        output = StringIO()
        with (
            in_directory(self.root),
            patch("u1_benchmark.v4_evidence.configure_gpu"),
            patch("u1_benchmark.v4_adapters.load_adapter", side_effect=self.factory),
        ):
            cli_integration.infer_session(session, incoming, output, self.root)
        loaded, failed = map(json.loads, output.getvalue().splitlines())
        self.assertEqual((loaded["status"], failed["status"]), ("ready", "failed"))
        self.assertEqual(failed["error_type"], "TimeoutError")
        diagnostic = failed["diagnostic"]
        self.assertEqual((diagnostic["phase"], diagnostic["code"]), ("inference", "timeout"))
        self.assertEqual(diagnostic["precision_error_type"], "PrecisionError")
        self.assertNotIn(SECRET, output.getvalue())
        self.assertEqual(incoming.read(), request)
        self.adapters[0].close.assert_called_once_with()

    def test_inference_hides_resolved_paths_in_load_and_prediction_metadata(self):
        spec = self.local_config()["baseline"]

        def echo_paths(adapter):
            adapter.metadata["precision"] = {
                "version": 2,
                "parameter_dtypes": ["float32"],
                "autocast_enabled": False,
                "autocast_dtype": None,
                "policy": "explicit",
                "tensor_roles": {
                    adapter.spec[key]["path"]: {"dtypes": ["float32"], "device_type": "cpu"}
                    for key in ("weights", "tokenizer")
                },
            }
            adapter.metadata["artifacts"] = {
                "precision": "adapter-defined",
                "module": adapter.spec["adapter"]["module"],
                "root": str(Path(adapter.spec["weights"]["path"]).parent),
                "note": "source=" + adapter.spec["weights"]["path"],
                "template": adapter.spec["template"]["path"],
            }

        self.adapter_hook = echo_paths
        session = {"environment": "/fixture", "variant": spec, "batch_size": 1}
        incoming = StringIO('{"operation":"load"}\n{"operation":"predict","inputs":["hello"]}\n')
        output = StringIO()
        with (
            in_directory(self.root),
            patch("u1_benchmark.v4_evidence.configure_gpu"),
            patch("u1_benchmark.v4_adapters.load_adapter", side_effect=self.factory),
        ):
            cli_integration.infer_session(session, incoming, output, self.root)
        self.assertNotIn(str(self.root), output.getvalue())
        loaded, predicted = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(loaded["status"], "ready")
        self.assertEqual(predicted["outputs"], [{"label": "safe"}])
        for record in (loaded, predicted):
            self.assertEqual(record["metadata"]["artifacts"]["note"], "source=[redacted-input]")
            self.assertEqual(record["metadata"]["artifacts"]["precision"], "adapter-defined")
            self.assertEqual(record["metadata"]["artifacts"]["root"], "[redacted-input]")
            self.assertEqual(
                set(record["metadata"]["precision"]["tensor_roles"]),
                {"role-sha256:" + digest(str(self.root / key)) for key in ("weights", "tokenizer")},
            )
        self.assertIn(
            str(self.root / "weights"), self.adapters[0].metadata["precision"]["tensor_roles"]
        )
        self.assertEqual(
            self.adapters[0].metadata["artifacts"]["note"], f"source={self.root}/weights"
        )
        self.assertEqual(spec["weights"]["path"], "./weights")

    def test_inference_checks_local_sources_before_runtime_and_loading(self):
        cfg = self.local_config()
        session = {"environment": "/fixture", "variant": cfg["baseline"], "batch_size": 1}
        with (
            in_directory(self.root),
            patch("u1_benchmark.v4_evidence.configure_gpu") as configure,
            patch("u1_benchmark.v4_adapters.load_adapter") as load,
        ):
            (self.root / "weights/fixture.json").write_text("changed")
            output = StringIO()
            cli_integration.infer_session(
                session, StringIO('{"operation":"load"}\n'), output, self.root
            )
            self.assertIn('"status": "failed"', output.getvalue())
            self.assertIn("ConfigurationError", output.getvalue())
            self.assertNotIn(str(self.root), output.getvalue())
            configure.assert_not_called()
            load.assert_not_called()

    def test_private_root_tampering_is_rejected(self):
        path, _ = self.local_worker_job()
        locations = Path(read(path)["resolved_path"]).parent / ".private/local_sources.json"
        write(locations, {"root": str(ROOT)})
        with in_directory(ROOT):
            result = self.execute(path)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error_type"], "ValueError")
        self.runtime.assert_not_called()

    def test_cached_external_adapter_hash_is_still_checked(self):
        cfg = self.local_config()
        loaded = config.resolve_local_spec(cfg["baseline"], self.root)
        external_module(loaded)
        self.external_module.write_text("changed source")
        with self.assertRaisesRegex(ValueError, "source hash mismatch"):
            external_module(loaded)

    def test_home_relative_module_has_the_same_identity_in_both_processes(self):
        spec = self.local_config()["baseline"]
        spec["adapter"]["module"] = "~/" + self.external_module.name
        with patch.dict(os.environ, HOME=str(self.root)), in_directory(ROOT):
            client = external_module(spec)
            worker = external_module(config.resolve_local_spec(spec, self.root))
        self.assertIs(client, worker)

    def test_root_directory_does_not_redact_innocent_metadata_slashes(self):
        path, _ = self.local_worker_job(source_root=Path("/"))
        factory = self.factory

        def load(spec, directory):
            adapter = factory(spec, directory)
            adapter.metadata["artifacts"] = {"note": "/tmp cache / is metadata"}
            return adapter

        self.factory = load
        with in_directory(ROOT):
            result = self.execute(path)
        self.assertEqual(result["status"], "passed", result.get("error_type"))
        self.assertEqual(result["metadata"]["artifacts"]["note"], "/tmp cache / is metadata")
