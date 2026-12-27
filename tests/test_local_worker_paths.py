"""CPU checks for private, caller-relative worker source resolution."""

import os
import zipfile
from contextlib import contextmanager
from copy import deepcopy
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from test_u1_v4_execution import Fixture, input_rows

from guardrail_tuner.u1_bridge import execution, make_plan, speed_plan
from u1_benchmark import cli_integration
from u1_benchmark import v4_config as config
from u1_benchmark import v4_privacy as privacy
from u1_benchmark import v4_runner as runner
from u1_benchmark.core import ROOT, digest, read, sha, write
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

    def local_config(self):
        cfg = self.cfg(pilot=False)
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
