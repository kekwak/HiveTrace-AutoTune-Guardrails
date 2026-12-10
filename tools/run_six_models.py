"""Sequential operational wrapper; all inference and measurement stay in existing CLIs."""

import argparse
import copy
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("promptguard", "gliguard", "opir_multilang", "opir_large", "lunaris", "nandi")
_CANCEL_GRACE_SECONDS = 20
sys.path.insert(0, str(ROOT))


class Blocked(Exception):
    def __init__(self, code):
        self.code = code


def read(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise Blocked("invalid_artifact")
    return value


def save(path, value, *, exclusive=True):
    with Path(path).open("x" if exclusive else "w", encoding="utf-8") as stream:
        os.chmod(path, 0o600)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def launch(args, stdout, stderr, seconds):
    """Keep diagnostics local and cancel owned descendants across sessions."""
    import psutil

    from u1_benchmark.process import child_environment

    env = child_environment()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT)))
    with stdout.open("x") as out, stderr.open("x") as err:
        os.chmod(stdout, 0o600)
        os.chmod(stderr, 0o600)
        # exec preserves the CLI PID/argv/environment but not nohup's ignored
        # SIGINT. Reset only in this child, without threaded-parent preexec_fn.
        command = [sys.executable, "-c", (
            "import os, signal, sys; "
            "signal.signal(signal.SIGINT, signal.SIG_DFL); "
            "os.execvp(sys.argv[1], sys.argv[1:])"
        ), *[str(a) for a in args]]
        process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=out, stderr=err,
            start_new_session=True,
        )
        root = psutil.Process(process.pid)
        descendants = set()

        def snapshot():
            # Retain identities before reparenting; refresh known children too,
            # since a still-live worker can spawn during the grace period.
            for parent in (root, *descendants):
                try:
                    descendants.update(parent.children(recursive=True))
                except psutil.Error:
                    pass

        try:
            process.wait(timeout=seconds)
        except BaseException:
            snapshot()
            try:
                root.send_signal(signal.SIGINT)
            except psutil.Error:
                pass
            try:
                process.wait(timeout=_CANCEL_GRACE_SECONDS)
            except (subprocess.TimeoutExpired, OSError):
                pass
            raise
        finally:
            snapshot()
            # psutil checks PID reuse before signalling. Never signal a bare
            # PID/group: workers may own separate sessions or outlive the CLI.
            for child in (*descendants, root):
                try:
                    child.kill()
                except psutil.Error:
                    pass
            try:
                process.wait(timeout=5)
                psutil.wait_procs(descendants, timeout=5)
            except (subprocess.TimeoutExpired, psutil.Error, OSError):
                pass
    return process.returncode


def inside(root, path):
    path = Path(path)
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise Blocked("unsafe_artifact_path")
    return path


def smoke_decision(directory, config, requested):
    """Use runner completeness, then require explicit no-op coverage of every rule/cell."""
    from u1_benchmark.v4_planning import cells

    summary = read(inside(directory, directory / "summary.json"))
    expected = set(cells(config))
    if (summary.get("complete") is not True or summary.get("status") != "preflight_passed"
            or set(summary.get("cells", {})) != {f"{b}/{s}" for b, s in expected}
            or any(c.get("complete") is not True for c in summary["cells"].values())):
        raise Blocked("smoke_incomplete")
    proofs = {}
    for path in sorted(directory.glob("jobs/*/job.json")):
        job = read(inside(directory, path))
        if job.get("stage") != "preflight" or job.get("variant") != "candidate":
            continue
        key = (job.get("bucket"), job.get("batch_size"))
        if key not in expected or key in proofs:
            raise Blocked("smoke_invalid_evidence")
        result = read(inside(directory, path.with_name("result.json")))
        if result.get("status") != "passed":
            raise Blocked("smoke_incomplete")
        proof = result.get("backend_proof", {}).get("team_rules")
        if not isinstance(proof, dict) or set(proof.get("requested", [])) != set(requested):
            raise Blocked("smoke_missing_rule_proof")
        scopes = proof.get("observed_scopes")
        if not isinstance(scopes, list) or not scopes:
            raise Blocked("smoke_missing_rule_proof")
        noop = True
        for scope in scopes:
            applied, active, skipped = (scope.get("applied"), scope.get("already_active"),
                                        scope.get("skipped"))
            if (not isinstance(applied, list) or not isinstance(active, list)
                    or not isinstance(skipped, dict)
                    or set(requested) - (set(applied) | set(active) | set(skipped))):
                raise Blocked("smoke_missing_rule_proof")
            noop &= not applied
        proofs[key] = noop
    if set(proofs) != expected:
        raise Blocked("smoke_incomplete")
    return "baseline" if all(proofs.values()) else "eval"


def run(output, budget_seconds, *, models=MODELS, config_dir=None, runner=None, clock=None):
    if (not math.isfinite(budget_seconds) or budget_seconds <= 0
            or not models or len(set(models)) != len(models) or set(models) - set(MODELS)):
        raise ValueError("Invalid model selection or budget")
    runner, clock = runner or launch, clock or time.monotonic
    config_dir = Path(config_dir or ROOT / "configs/v4").resolve()
    output = Path(output).expanduser()
    if output.is_symlink():
        raise ValueError("Output cannot be a symlink")
    output = output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    deadline = clock() + budget_seconds
    state = {"status": "running", "budget_seconds": budget_seconds, "models": {},
             "gpu_status": "unverified_by_harness", "quality_evaluated": False}

    def persist():
        save(output / "status.json", state, exclusive=False)

    persist()
    for model in models:
        target = output / model
        target.mkdir(mode=0o700)
        item = {"status": "running", "phase": "inputs", "stages": []}
        state["models"][model] = item
        persist()

        def remaining():
            seconds = deadline - clock()
            if seconds < 1:
                raise Blocked("budget_exhausted")
            return seconds

        def bounded(config):
            config = copy.deepcopy(config)
            config["timeout_seconds"] = min(config.get("timeout_seconds", 36000),
                                             36000, int(remaining()))
            return config

        def step(phase, command):
            remaining()
            item["phase"] = phase
            out, err = target / (phase + ".stdout.log"), target / (phase + ".stderr.log")
            record = {"phase": phase, "status": "running", "stdout": str(out), "stderr": str(err)}
            item["stages"].append(record)
            persist()
            try:
                record["returncode"] = runner(command, out, err, remaining())
                record["status"] = "passed" if record["returncode"] == 0 else "failed"
            except (subprocess.TimeoutExpired, TimeoutError):
                record["status"] = "timeout"
                raise Blocked("stage_timeout") from None
            except Blocked:
                record["status"] = "not_run"
                raise
            except KeyboardInterrupt:
                record["status"] = "interrupted"
                raise
            except Exception:
                record["status"] = "failed"
                raise
            finally:
                persist()
            return record["returncode"] == 0

        try:
            remaining()
            source = config_dir / (model + ".json")
            raw = read(source)
            if raw.get("mode", "baseline") != "baseline" or raw.get("candidate") is not None:
                raise Blocked("baseline_config_required")
            environment = Path(raw["environment"]).expanduser()
            if not environment.is_absolute():
                raise Blocked("absolute_environment_required")
            python = environment / "venv/bin/python"
            if not python.is_file():
                raise Blocked("pinned_environment_missing")
            cli = [str(python), "-m", "guardrail_tuner"]
            benchmark = [str(python), str(ROOT / "tools/benchmark.py")]
            save(target / "input.private.json", raw)
            config_path = target / "plan-input.private.json"
            save(config_path, bounded(raw))
            plan_path = target / "plan.private.json"
            if not step("gtplan", cli + ["plan", "--config", str(config_path),
                                         "--output", str(plan_path)]):
                raise Blocked("plan_failed")
            document = read(inside(target, plan_path))
            if document.get("plan_version") != 2 or document.get("status") not in (
                    "unverified", "no_applicable_rules"):
                raise Blocked("plan_not_executable")
            config = document["config"]
            rules = document.get("rules", {}).get("rules")
            if not isinstance(rules, list) or any(not isinstance(r, str) for r in rules):
                raise Blocked("invalid_plan_rules")
            branch = "baseline" if not rules else "eval"
            reason = "empty_plan" if not rules else "rules_active"
            if rules:
                smoke = bounded(config)
                smoke.update(mode="smoke", pilot=False)
                smoke.pop("baseline_ref", None)
                smoke_path = target / "smoke.private.json"
                save(smoke_path, smoke)
                smoke_dir = target / "smoke"
                if not step("smoke", benchmark + ["preflight", "--config", str(smoke_path),
                            "--environment", str(environment), "--output", str(smoke_dir)]):
                    raise Blocked("smoke_failed")
                branch = smoke_decision(smoke_dir, smoke, rules)
                reason = "all_rules_noop" if branch == "baseline" else "rules_active"
            item.update(branch=branch, reason=reason)
            destination = target / ("baseline" if branch == "baseline" else "evaluation")
            item["result_path"] = str(destination)
            if branch == "baseline":
                baseline = bounded(config)
                baseline.update(mode="baseline", pilot=False)
                baseline.pop("candidate", None)
                baseline.pop("baseline_ref", None)
                path = target / "baseline.private.json"
                save(path, baseline)
                passed = step("baseline", benchmark + ["run", "--config", str(path),
                              "--environment", str(environment), "--output", str(destination)])
            else:
                evaluation = copy.deepcopy(document)
                evaluation["config"] = bounded(config)
                path = target / "eval-plan.private.json"
                save(path, evaluation)
                passed = step("gteval", cli + ["eval", "--config", str(path),
                              "--output", str(destination)])
            # Even failed measurements get the existing offline diagnostic report.
            reported = step("report", cli + ["report", str(destination), "--debug"])
            item["report_path"] = str(target / "report.stdout.log")
            if not passed:
                raise Blocked("measurement_incomplete")
            if not reported:
                raise Blocked("report_failed")
            report = read(target / "report.stdout.log")
            if report.get("complete") is not True:
                raise Blocked("report_incomplete")
            item["status"] = "baseline_only" if branch == "baseline" else "completed"
        except Blocked as error:
            item.update(status="blocked", diagnostic_code=error.code)
        except KeyboardInterrupt:
            item.update(status="interrupted", diagnostic_code="interrupted")
            state["status"] = "interrupted"
            persist()
            raise
        except Exception:
            # No exception text, arbitrary class name, command line, or input in public status.
            item.update(status="blocked", diagnostic_code="input_or_process_error")
        finally:
            persist()
    state["status"] = ("completed" if all(i["status"] in ("completed", "baseline_only")
                                         for i in state["models"].values()) else "partial")
    persist()
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--budget-seconds", required=True, type=float)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--config-dir", type=Path, default=ROOT / "configs/v4")
    args = parser.parse_args()
    try:
        state = run(args.output, args.budget_seconds,
                    models=args.models, config_dir=args.config_dir)
    except KeyboardInterrupt:
        return 130
    except Exception:
        print(json.dumps({"status": "blocked", "diagnostic_code": "harness_setup_failed"}))
        return 1
    print(json.dumps({"status": state["status"], "models": {
        m: {k: v for k, v in item.items() if k in ("status", "diagnostic_code", "branch", "reason")}
        for m, item in state["models"].items()}}))
    return 0 if state["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
