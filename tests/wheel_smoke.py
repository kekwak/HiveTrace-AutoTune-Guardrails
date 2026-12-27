"""Standalone installed-wheel CPU smoke (Python 3.10/3.12).

Invocation, with cwd OUTSIDE the checkout and no PYTHONPATH::

    /absolute/wheel-venv/bin/python /absolute/tests/wheel_smoke.py

Requires guardrail-tuner[serve,quality] already installed in that interpreter.
Reads only this script, fixtures/wheel/worker.py, and installed resources.
Creates an offline synthetic Hub cache and disposable stdlib-only model venv.
CLI, resource selection, subprocess JSONL, HTTP, validation, report rebuilding
and archive writing are real. Model construction / GPU setup / measurement
are test-only doubles in the model venv, NEVER in the installed CLI venv.
The eval case is baseline-only synthetic historical v4, not v5/v6 measurement,
candidate/rule application, GPU correctness, dataset delivery, quality scoring,
environment provisioning, lock verification, concurrency or performance proof.
Those require separate tests. No network is used except loopback HTTP.
"""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import sysconfig
import tempfile
import time
import urllib.error
import urllib.request
import venv
import zipfile
from pathlib import Path


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def run(command, cwd, env, code=0):
    result = subprocess.run(
        [str(x) for x in command], cwd=cwd, env=env, text=True, capture_output=True, timeout=90
    )
    require(
        result.returncode == code,
        f"{command}: expected exit {code}, got {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
    )
    return result.stdout


def serve(command, cwd, env, expected):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with tempfile.TemporaryFile(mode="w+") as log:
        process = subprocess.Popen(
            [str(x) for x in command] + ["--port", str(port)],
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                require(process.poll() is None, "serve exited before readiness")
                try:
                    with opener.open(f"http://127.0.0.1:{port}/readyz", timeout=1) as response:
                        if response.status == 200:
                            break
                except (OSError, urllib.error.URLError):
                    time.sleep(0.1)
            else:
                raise AssertionError("serve readiness deadline")
            for inputs in (["ordinary request", "unsafe request"], ["another request"]):
                request = urllib.request.Request(
                    f"http://127.0.0.1:{port}/infer",
                    data=json.dumps({"inputs": inputs}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with opener.open(request, timeout=10) as response:
                    require(
                        json.load(response)["outputs"] == expected[: len(inputs)],
                        "serve/run output mismatch",
                    )
        except BaseException:
            log.seek(0)
            print(log.read(), file=sys.stderr)
            raise
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
                raise AssertionError("serve failed to shut down")
        # Uvicorn re-raises the original signal after graceful shutdown.
        # Worker closure is independently checked in the event log below.
        require(process.returncode in (0, -signal.SIGTERM), f"serve exit {process.returncode}")


def main():
    require("PYTHONPATH" not in os.environ, "Unset PYTHONPATH before wheel smoke")
    import guardrail_tuner
    from guardrail_tuner.resources import root

    package = Path(guardrail_tuner.__file__).resolve().parent
    runtime = root().resolve()
    require(runtime == package / "_runtime", "Not a bundled wheel runtime")
    require(package.is_relative_to(Path(sys.prefix).resolve()), "Package outside wheel venv")
    scripts = Path(sysconfig.get_path("scripts"))
    gt, alias = scripts / "gt", scripts / "guardrail-tuner"
    require(gt.is_file() and alias.is_file(), "Missing installed entry points")
    importlib.metadata.version("fastapi")
    importlib.metadata.version("uvicorn")
    importlib.metadata.version("huggingface-hub")
    importlib.metadata.version("pyarrow")
    fixture = Path(__file__).resolve().parent / "fixtures/wheel/worker.py"
    fixture_bytes = fixture.read_bytes()
    with tempfile.TemporaryDirectory(prefix="gt-wheel-smoke-") as temporary:
        work = Path(temporary)
        cwd = work / "untrusted-cwd"
        cwd.mkdir()
        env = os.environ.copy()
        for key in (
            "PYTHONPATH",
            "PYTHONHOME",
            "VIRTUAL_ENV",
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
        ):
            env.pop(key, None)
        env.update(
            HOME=str(work / "home"),
            XDG_CACHE_HOME=str(work / "cache"),
            HF_HOME=str(work / "hub-home"),
            HF_HUB_CACHE=str(work / "hub"),
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            TRANSFORMERS_OFFLINE="1",
            CUDA_VISIBLE_DEVICES="",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONNOUSERSITE="1",
            TMPDIR=str(work),
        )
        # Hostile cwd resources must not shadow the installed distribution.
        for name in ("u1_benchmark/__init__.py", "guardrail_tuner.py", "tools/u1_cli_worker.py"):
            path = cwd / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("raise RuntimeError('cwd shadow used')\n")
        write(cwd / "configs/v4/promptguard.json", {"poison": True})
        help_text = run([gt, "--help"], cwd, env)
        require(help_text == run([alias, "--help"], cwd, env), "Entry point help differs")
        require("{inspect,plan,eval,report,run,serve}" in help_text, "Unexpected public commands")
        for removed in (
            "datasets",
            "optimize",
            "benchmark",
            "tune-model",
            "check-generation",
            "compare-app",
        ):
            run([gt, removed], cwd, env, code=2)

        preset = json.loads((runtime / "configs/v4/promptguard.json").read_text())
        source = preset["baseline"]["weights"]
        model, revision = source["repo"], source["revision"]
        snapshot = work / "hub" / ("models--" + model.replace("/", "--")) / "snapshots" / revision
        write(
            snapshot / "config.json",
            {
                "model_type": "deberta-v2",
                "architectures": ["DebertaV2ForSequenceClassification"],
                "relative_attention": True,
            },
        )
        inspected = json.loads(run([gt, "inspect", model, "--revision", revision], cwd, env))
        require(inspected["resolved_revision"] == revision, "Unpinned inspect")
        pinned = work / "pinned.json"
        run([gt, "plan", model, "--revision", revision, "--output", pinned], cwd, env)
        planned = json.loads(pinned.read_text())
        require(
            planned["plan_version"] == 2 and planned["config"]["baseline"] == preset["baseline"],
            "Packaged pinned preset was not preserved",
        )
        require(planned["rules"]["rules"], "Pinned plan has no candidate rules")
        # Planning an explicit graph must work without the model venv or any weights.
        graph_path = work / "classifier.onnx"
        graph_plan = work / "external.json"
        command = [
            gt,
            "plan",
            "--config",
            runtime / "configs/v4/promptguard.json",
            "--onnx",
            graph_path,
            "--output",
            graph_plan,
        ]
        if importlib.util.find_spec("onnx") is None:
            failure = json.loads(run(command, cwd, env, code=1))
            require("onnx" in failure["action"], "Missing ONNX extra not explained")
            require(not graph_plan.exists(), "Invalid graph produced a plan")
        else:
            from onnx import TensorProto, helper, save_model

            inputs = [
                helper.make_tensor_value_info(name, TensorProto.INT64, ["batch", "tokens"])
                for name in ("input_ids", "attention_mask")
            ]
            output = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 2])
            nodes = [
                helper.make_node("Mul", ["input_ids", "attention_mask"], ["masked"]),
                helper.make_node("Cast", ["masked"], ["values"], to=TensorProto.FLOAT),
                helper.make_node("ReduceMean", ["values"], ["mean"], axes=[1], keepdims=1),
                helper.make_node("Concat", ["mean", "mean"], ["logits"], axis=1),
            ]
            graph = helper.make_graph(nodes, "fixture", inputs, [output])
            save_model(
                helper.make_model(
                    graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10
                ),
                graph_path,
            )
            view = json.loads(run(command, cwd, env))
            require(view["status"] == "provenance_unverified", "Unexpected ONNX acceptance")
            expected = hashlib.sha256(graph_path.read_bytes()).hexdigest()
            require(view["onnx"]["sha256"] == expected, "Wrong ONNX file")
            graph_path.unlink()
            failure = json.loads(
                run(
                    [gt, "eval", "--config", graph_plan, "--output", work / "missing-graph"],
                    cwd,
                    env,
                    code=1,
                )
            )
            require("ONNX" in failure["action"], "Lost graph was not rejected before setup")
        before = pinned.read_bytes()
        run([gt, "plan", model, "--output", pinned], cwd, env, code=1)
        require(pinned.read_bytes() == before, "Plan overwritten")

        missing = json.loads(json.dumps(planned))
        missing["config"]["environment"] = str(work / "missing-environment")
        missing["config"].pop("environment_lock", None)
        missing_file = work / "missing.json"
        write(missing_file, missing)
        failure = json.loads(
            run(
                [
                    gt,
                    "run",
                    "--config",
                    missing_file,
                    "--variant",
                    "baseline",
                    "--text",
                    "ordinary request",
                ],
                cwd,
                env,
                code=1,
            )
        )
        require(failure["code"] == "environment_missing", "Missing environment not diagnosed")
        require(not (work / "missing-environment").exists(), "Environment created without consent")

        model_env = work / "model-environment"
        worker_venv = model_env / "venv"
        venv.EnvBuilder(with_pip=False, symlinks=True).create(worker_venv)
        worker_python = worker_venv / "bin/python"
        site = Path(
            run(
                [worker_python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                cwd,
                env,
            ).strip()
        )
        worker_fixture = site / "wheel_cpu_fixture.py"
        worker_fixture.write_bytes(fixture_bytes)
        (site / "wheel_cpu_bootstrap.py").write_text(
            "import os, runpy\ntry:\n"
            f"    runpy.run_path({str(worker_fixture)!r})['install']({str(runtime)!r})\n"
            "except BaseException:\n    import traceback\n"
            "    traceback.print_exc()\n    os._exit(97)\n"
        )
        (site / "wheel_cpu_bootstrap.pth").write_text("import wheel_cpu_bootstrap\n")

        # A pinned packaged plan uses the actual child path, mocked at the GPU edge.
        planned["config"]["environment"] = str(model_env)
        planned["config"].pop("environment_lock", None)
        execution_plan = work / "execution-plan.json"
        write(execution_plan, planned)
        for command in ("run", "serve"):
            run([gt, command, "--config", execution_plan], cwd, env, code=2)
        expected = [{"label": "safe"}, {"label": "unsafe"}]
        result = json.loads(
            run(
                [
                    gt,
                    "run",
                    "--config",
                    execution_plan,
                    "--variant",
                    "baseline",
                    "--text",
                    "ordinary request",
                    "--text",
                    "unsafe request",
                    "--debug",
                ],
                cwd,
                env,
            )
        )
        require(result["outputs"] == expected, "CPU fixture responses differ")
        require(
            result["metadata"]["implementation"] == "wheel_cpu_fixture", "Worker double not loaded"
        )
        serve(
            [
                gt,
                "serve",
                "--config",
                execution_plan,
                "--variant",
                "baseline",
                "--load-timeout",
                "20",
                "--inference-timeout",
                "10",
            ],
            cwd,
            env,
            expected,
        )

        # Unknown external capabilities legitimately produce a baseline-only plan.
        baseline = json.loads(json.dumps(preset))
        baseline.update(
            environment=str(model_env),
            timeout_seconds=60,
            buckets={"B1": {"min": 1, "max": 32}},
            batch_sizes_by_bucket={"B1": [1]},
            data={"path": str(work / "synthetic-data"), "manifest_sha256": "a" * 64},
        )
        baseline.pop("environment_lock", None)
        baseline["baseline"]["adapter"] = {
            "module": str(worker_fixture),
            "source_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
            "dependencies": {},
        }
        baseline["baseline"]["preparation"]["limit"] = 32
        baseline_file, plan_file = work / "baseline.json", work / "baseline-plan.json"
        write(baseline_file, baseline)
        run([gt, "plan", "--config", baseline_file, "--output", plan_file], cwd, env)
        require(
            json.loads(plan_file.read_text())["status"] == "no_applicable_rules",
            "Expected a legitimate baseline-only plan",
        )
        run(
            [gt, "run", "--config", plan_file, "--variant", "candidate", "--text", "request"],
            cwd,
            env,
            code=1,
        )
        output = work / "evaluation"
        evaluated = json.loads(
            run(
                [gt, "eval", "--config", plan_file, "--output", output, "--quiet", "--debug"],
                cwd,
                env,
            )
        )
        require(
            evaluated["complete"] and evaluated["status"] == "baseline_complete",
            "Synthetic baseline evaluation did not complete",
        )
        for source_path in (output, Path(str(output) + ".zip")):
            offline = json.loads(run([alias, "report", source_path, "--debug"], cwd, env))
            require(offline == evaluated, "eval/offline report mismatch")
        run([gt, "eval", "--config", plan_file, "--output", output, "--quiet"], cwd, env, code=1)
        with zipfile.ZipFile(str(output) + ".zip") as archive:
            require(
                not any(".private" in Path(name).parts for name in archive.namelist()),
                "Private plan leaked into archive",
            )
        # Rebuild evidence, not merely echo a previously saved report.json.
        damaged = next((output / "baseline/jobs").glob("*/result.json"))
        record = json.loads(damaged.read_text())
        record["status"] = "failed"
        write(damaged, record)
        rejected = json.loads(run([gt, "report", output, "--debug"], cwd, env, code=1))
        require(
            (rejected["status"], rejected["phase"], rejected["code"])
            == ("failed", "report", "invalid_archive"),
            "Corrupted evidence did not produce an invalid_archive error",
        )
        events = [json.loads(line) for line in (site / "events.jsonl").read_text().splitlines()]
        require(
            sum(e["event"] == "load" for e in events) == 2, "Expected one load per run/serve worker"
        )
        require(sum(e["event"] == "predict" for e in events) >= 3, "Missing real worker requests")
        require(sum(e["event"] == "close" for e in events) == 2, "Inference worker not closed")
        require(any(e["event"] == "eval" for e in events), "No evaluation subprocess")
        require(all(e["pid"] != os.getpid() for e in events), "Worker ran in harness process")
    print("wheel smoke passed: six commands, pinned plan, CPU worker, HTTP, eval/report")
    print("Synthetic v4 baseline and CPU doubles; no GPU/rules/quality/setup claims.")


if __name__ == "__main__":
    main()
