"""CPU-only subprocess fixtures; no weights, package installation, cloud, or GPU."""

import copy
import json
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from tools import build_six_model_locks as locks
from tools import run_six_models as harness


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def setup(tmp_path):
    config_dir = tmp_path / "configs"
    environment = tmp_path / "pinned"
    python = environment / "venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    raw = json.loads((harness.ROOT / "configs/v4/protectai.json").read_text())
    raw["environment"] = str(environment)
    for model in harness.MODELS:
        write(config_dir / (model + ".json"), raw)
    return config_dir, raw


class FakeCLI:
    def __init__(self, *, rules=("c12",), noop=False, incomplete=False, fail=None):
        self.rules, self.noop = list(rules), noop
        self.incomplete, self.fail = incomplete, fail
        self.calls = []
        self.configs = []

    def __call__(self, args, stdout, stderr, seconds):
        phase = stdout.name.split(".")[0]
        self.calls.append((phase, args, seconds))
        stdout.touch()
        stderr.touch()
        if phase == self.fail:
            return 1
        if "--config" in args:
            config = harness.read(args[args.index("--config") + 1])
            self.configs.append((phase, config))
        if phase == "gtplan":
            candidate = copy.deepcopy(config["baseline"])
            candidate["execution"]["rules"] = self.rules
            config.update(candidate=candidate, mode="search")
            document = {"plan_version": 2, "status": "unverified" if self.rules
                        else "no_applicable_rules", "config": config, "rules": {"rules": self.rules}}
            write(Path(args[args.index("--output") + 1]), document)
        elif phase == "smoke":
            output = Path(args[args.index("--output") + 1])
            cells = [(b, s) for b, sizes in config["batch_sizes_by_bucket"].items() for s in sizes]
            write(output / "summary.json", {"status": "preflight_passed", "complete": True,
                  "cells": {f"{b}/{s}": {"complete": True} for b, s in cells}})
            for i, (bucket, size) in enumerate(cells):
                if self.incomplete and i == len(cells) - 1:
                    continue
                directory = output / "jobs" / str(i)
                write(directory / "job.json", {"stage": "preflight", "variant": "candidate",
                      "bucket": bucket, "batch_size": size})
                proof = {"requested": self.rules, "observed_scopes": [{
                    "applied": [] if self.noop else self.rules, "already_active": [],
                    "skipped": {r: "structural no-op" for r in self.rules} if self.noop else {}}]}
                write(directory / "result.json", {"status": "passed", "backend_proof": {
                    "team_rules": proof}})
        elif phase == "report":
            write(stdout, {"complete": True, "status": "baseline_complete"})
        return 0


@pytest.mark.parametrize("rules,noop,expected", [
    ([], False, ["gtplan", "baseline", "report"]),
    (["c12"], True, ["gtplan", "smoke", "baseline", "report"]),
    (["c12"], False, ["gtplan", "smoke", "gteval", "report"]),
])
def test_branch_order_and_unchanged_workload(tmp_path, setup, rules, noop, expected):
    config_dir, raw = setup
    cli = FakeCLI(rules=rules, noop=noop)
    result = harness.run(tmp_path / "run", 120, models=["promptguard"],
                         config_dir=config_dir, runner=cli)
    assert [phase for phase, _, _ in cli.calls] == expected
    assert result["status"] == "completed"
    for phase, config in cli.configs:
        cfg = config["config"] if phase == "gteval" else config
        assert cfg["baseline"] == raw["baseline"]
        assert cfg["batch_sizes_by_bucket"] == raw["batch_sizes_by_bucket"]
        assert cfg["buckets"] == raw["buckets"]
        assert 0 < cfg["timeout_seconds"] <= 120
        if phase == "baseline":
            assert cfg["mode"] == "baseline" and "candidate" not in cfg
    assert all(args[0] == str(Path(raw["environment"]) / "venv/bin/python")
               and 0 < seconds <= 120 for _, args, seconds in cli.calls)
    assert stat.S_IMODE((tmp_path / "run").stat().st_mode) == 0o700
    assert stat.S_IMODE((tmp_path / "run/promptguard/input.private.json").stat().st_mode) == 0o600


def test_incomplete_smoke_blocks_model_but_continues(tmp_path, setup):
    config_dir, _ = setup
    cli = FakeCLI(incomplete=True)
    result = harness.run(tmp_path / "run", 120, models=["gliguard", "nandi"],
                         config_dir=config_dir, runner=cli)
    assert [p for p, _, _ in cli.calls] == ["gtplan", "smoke", "gtplan", "smoke"]
    assert all(i["diagnostic_code"] == "smoke_incomplete" for i in result["models"].values())


@pytest.mark.parametrize("excluded,noop,expected", [
    (False, False, ["gtplan", "smoke", "baseline"]),
    (True, False, ["gtplan", "smoke", "baseline", "gteval", "report"]),
    (True, True, ["gtplan", "smoke", "baseline", "report"]),
])
def test_oom_smoke_verifies_one_baseline_before_any_candidate(tmp_path, setup, excluded, noop, expected):
    config_dir, _ = setup
    cli = FakeCLI(noop=noop)
    selected = []

    def runner(args, out, err, seconds):
        code = cli(args, out, err, seconds)
        phase = out.name.split(".")[0]
        if phase == "smoke":
            summary_path = out.parent / "smoke/summary.json"
            summary = harness.read(summary_path)
            key = next(iter(summary["cells"]))
            selected.append(key)
            summary.update(status="smoke_partial_oom", complete=False)
            summary["cells"][key].update(complete=False, oom_variants=["candidate"])
            write(summary_path, summary)
            path = out.parent / "smoke/jobs/0/result.json"
            write(path, {"status": "oom"})
            return 1
        if phase == "baseline":
            cells = {key: {"complete": True, "status": "baseline_complete"}
                     for key in harness.read(out.parent / "smoke/summary.json")["cells"]}
            if excluded:
                cells[selected[0]] = {"complete": False, "status": "unsupported_oom"}
            write(out.parent / "baseline/summary.json", {
                "status": "baseline_partial_oom" if excluded else "baseline_complete",
                "complete": not excluded, "cells": cells})
        if phase == "gteval":
            assert args[args.index("--baseline-ref") + 1] == str(out.parent / "baseline")
        return code

    result = harness.run(tmp_path / "run", 120, models=["nandi"],
                         config_dir=config_dir, runner=runner)
    assert [phase for phase, _, _ in cli.calls] == expected
    item = result["models"]["nandi"]
    if not excluded:
        assert item["diagnostic_code"] == "smoke_candidate_oom_regression"
        assert item["regression_stage"] == "smoke" and item["measured"] is False


def test_oom_smoke_does_not_hide_other_worker_failure(tmp_path, setup):
    config_dir, _ = setup
    cli = FakeCLI()

    def runner(args, out, err, seconds):
        code = cli(args, out, err, seconds)
        if out.name == "smoke.stdout.log":
            root = out.parent / "smoke"
            summary = harness.read(root / "summary.json")
            first = next(iter(summary["cells"]))
            summary.update(status="smoke_partial_oom", complete=False)
            summary["cells"][first].update(complete=False, oom_variants=["candidate"])
            write(root / "summary.json", summary)
            write(root / "jobs/0/result.json", {"status": "oom"})
            write(root / "jobs/1/result.json", {"status": "failed"})
            return 1
        return code

    result = harness.run(tmp_path / "run", 120, models=["nandi"],
                         config_dir=config_dir, runner=runner)
    assert result["models"]["nandi"]["diagnostic_code"] == "smoke_incomplete"
    assert [phase for phase, _, _ in cli.calls] == ["gtplan", "smoke"]


def test_one_blocked_model_does_not_block_next_model(tmp_path, setup):
    config_dir, _ = setup
    bad, good = FakeCLI(incomplete=True), FakeCLI()

    def runner(args, out, err, seconds):
        return (bad if out.parent.name == "gliguard" else good)(args, out, err, seconds)

    result = harness.run(tmp_path / "run", 120, models=["gliguard", "nandi"],
                         config_dir=config_dir, runner=runner)
    assert result["models"]["gliguard"]["status"] == "blocked"
    assert result["models"]["nandi"]["status"] == "completed"
    assert [p for p, _, _ in good.calls] == ["gtplan", "smoke", "gteval", "report"]


@pytest.mark.parametrize("mutation", ["missing_proof", "unaccounted_rule", "missing_scope"])
def test_noop_requires_explicit_evidence_for_all_rules(tmp_path, setup, mutation):
    config_dir, _ = setup
    cli = FakeCLI(noop=True)

    def runner(args, out, err, seconds):
        code = cli(args, out, err, seconds)
        if out.name == "smoke.stdout.log":
            path = next((out.parent / "smoke/jobs").glob("*/result.json"))
            result = harness.read(path)
            proof = result["backend_proof"]["team_rules"]
            if mutation == "missing_proof":
                result["backend_proof"] = {}
            elif mutation == "unaccounted_rule":
                proof["observed_scopes"][0]["skipped"] = {}
            else:
                proof["observed_scopes"] = []
            write(path, result)
        return code

    result = harness.run(tmp_path / "run", 120, models=["nandi"],
                         config_dir=config_dir, runner=runner)
    assert result["models"]["nandi"]["diagnostic_code"] == "smoke_missing_rule_proof"
    assert [p for p, _, _ in cli.calls] == ["gtplan", "smoke"]


def test_any_active_scope_requires_real_eval(tmp_path, setup):
    config_dir, _ = setup
    cli = FakeCLI(noop=True)

    def runner(args, out, err, seconds):
        code = cli(args, out, err, seconds)
        if out.name == "smoke.stdout.log":
            path = next((out.parent / "smoke/jobs").glob("*/result.json"))
            result = harness.read(path)
            result["backend_proof"]["team_rules"]["observed_scopes"].append(
                {"applied": ["c12"], "already_active": [], "skipped": {}})
            write(path, result)
        return code

    result = harness.run(tmp_path / "run", 120, models=["nandi"],
                         config_dir=config_dir, runner=runner)
    assert result["models"]["nandi"]["branch"] == "eval"
    assert [p for p, _, _ in cli.calls] == ["gtplan", "smoke", "gteval", "report"]


@pytest.mark.parametrize("phase,expected", [
    ("gtplan", ["gtplan"]), ("smoke", ["gtplan", "smoke"]),
    ("gteval", ["gtplan", "smoke", "gteval", "report"]),
    ("report", ["gtplan", "smoke", "gteval", "report"]),
])
def test_subprocess_failures_keep_logs_and_status(tmp_path, setup, phase, expected):
    config_dir, _ = setup
    cli = FakeCLI(fail=phase)
    result = harness.run(tmp_path / "run", 120, models=["nandi"],
                         config_dir=config_dir, runner=cli)
    assert result["status"] == "partial"
    assert [p for p, _, _ in cli.calls] == expected
    saved = harness.read(tmp_path / "run/status.json")
    assert saved["models"]["nandi"]["status"] == "blocked"
    assert all(Path(s["stderr"]).exists() for s in saved["models"]["nandi"]["stages"])


def test_budget_exhaustion_does_not_launch_or_reduce_cells(tmp_path, setup):
    config_dir, _ = setup
    cli = FakeCLI()
    now = [0.0]

    def runner(*args):
        result = cli(*args)
        now[0] += 10
        return result

    result = harness.run(tmp_path / "run", 15, models=["nandi", "lunaris"],
                         config_dir=config_dir, runner=runner, clock=lambda: now[0])
    assert [p for p, _, _ in cli.calls] == ["gtplan", "smoke"]
    assert [seconds for _, _, seconds in cli.calls] == [15, 5]
    assert all(i["diagnostic_code"] == "budget_exhausted" for i in result["models"].values())


def test_timeout_and_exception_messages_are_not_public(tmp_path, setup):
    config_dir, _ = setup

    def fail(*_):
        raise RuntimeError("private-input TOKEN=do-not-save")

    result = harness.run(tmp_path / "run", 20, models=["nandi"],
                         config_dir=config_dir, runner=fail)
    assert "TOKEN" not in json.dumps(result)
    assert "private-input" not in (tmp_path / "run/status.json").read_text()

    def timeout(*_):
        raise subprocess.TimeoutExpired("private-command", 1)

    result = harness.run(tmp_path / "timeout", 20, models=["nandi"],
                         config_dir=config_dir, runner=timeout)
    assert result["models"]["nandi"]["diagnostic_code"] == "stage_timeout"


@pytest.mark.parametrize("budget", [0, -1, float("nan"), float("inf")])
def test_invalid_budget_is_rejected_before_writes(tmp_path, budget):
    with pytest.raises(ValueError):
        harness.run(tmp_path / "run", budget)
    assert not (tmp_path / "run").exists()


def test_output_reuse_and_symlink_are_rejected(tmp_path, setup):
    config_dir, _ = setup
    output = tmp_path / "run"
    output.mkdir()
    with pytest.raises(FileExistsError):
        harness.run(output, 20, config_dir=config_dir)
    alias = tmp_path / "alias"
    alias.symlink_to(output)
    with pytest.raises(ValueError):
        harness.run(alias, 20, config_dir=config_dir)
    with pytest.raises(harness.Blocked):
        harness.inside(output, output / "../outside.json")


@pytest.fixture
def process_cli(tmp_path):
    script = tmp_path / "process_cli.py"
    script.write_text('''\
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

mode, directory = sys.argv[1], Path(sys.argv[2])
with (directory / "pids").open("a") as stream:
    stream.write(str(os.getpid()) + "\\n")
if mode == "worker":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if len(sys.argv) > 4:
        ready = directory / "grandchild.ready"
        subprocess.Popen([sys.executable, __file__, "worker", str(directory), str(ready)],
                         start_new_session=True)
        deadline = time.monotonic() + 5
        while not ready.exists():
            if time.monotonic() > deadline:
                raise RuntimeError("fixture grandchild did not start")
            time.sleep(0.01)
    Path(sys.argv[3]).touch()
    time.sleep(60)
    sys.exit(0)

workers = []
def spawn():
    ready = directory / ("worker-" + str(len(workers)) + ".ready")
    command = [sys.executable, __file__, "worker", str(directory), str(ready)]
    if mode == "nested":
        command.append("nested")
    workers.append(subprocess.Popen(command, start_new_session=True))
    deadline = time.monotonic() + 5
    while not ready.exists():
        if time.monotonic() > deadline:
            raise RuntimeError("fixture worker did not start")
        time.sleep(0.01)

def interrupt(*_):
    if mode == "late":
        spawn()
        (directory / "interrupted").touch()
        return
    if mode == "cooperative":
        for worker in workers:
            worker.terminate()
            worker.wait(timeout=5)
        (directory / "cleaned").touch()
    (directory / "interrupted").touch()
    sys.exit(0)

# Match a CLI that leaves an inherited ignored SIGINT untouched.
if mode != "ignore" and signal.getsignal(signal.SIGINT) != signal.SIG_IGN:
    signal.signal(signal.SIGINT, interrupt)
else:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
spawn()
print("private-stdout TOKEN=fixture-only", flush=True)
print("private-stderr TOKEN=fixture-only", file=sys.stderr, flush=True)
(directory / "ready").touch()
while True:
    time.sleep(0.01)
''')
    yield script
    # Also clean up after assertion failures or a regressed launcher. Verify
    # fixture ownership before signalling any PID read from the registry.
    if (tmp_path / "pids").exists():
        for pid in (tmp_path / "pids").read_text().splitlines():
            try:
                process = psutil.Process(int(pid))
                if str(script) in process.cmdline():
                    process.kill()
                    process.wait(timeout=5)
            except (psutil.NoSuchProcess, psutil.TimeoutExpired):
                pass


def wait_for(path):
    deadline = time.monotonic() + 5
    while not path.exists():
        if time.monotonic() >= deadline:
            pytest.fail("subprocess fixture did not become ready")
        time.sleep(0.01)


@pytest.mark.parametrize("mode,cancellation", [
    ("cooperative", "timeout"), ("ignore", "timeout"),
    ("abandon", "timeout"), ("late", "timeout"), ("nested", "timeout"),
    ("cooperative", "interrupt"), ("cooperative", "signal_error"),
])
def test_launcher_cancels_real_separate_sessions(
        tmp_path, process_cli, monkeypatch, capsys, mode, cancellation):
    original_wait = subprocess.Popen.wait
    original_errors = []
    stage_timeout = 0.01

    def wait(process, timeout=None):
        if timeout == stage_timeout:
            wait_for(tmp_path / "ready")
            pids = (tmp_path / "pids").read_text().splitlines()
            assert len({os.getsid(int(pid)) for pid in pids}) == len(pids)
            if cancellation == "interrupt":
                error = KeyboardInterrupt("private-interrupt")
                original_errors.append(error)
                raise error
        try:
            return original_wait(process, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            if timeout == stage_timeout:
                original_errors.append(error)
            raise

    if cancellation == "signal_error":
        original_signal = psutil.Process.send_signal

        def send_signal(process, sig):
            if sig == signal.SIGINT:
                raise psutil.AccessDenied(process.pid)
            return original_signal(process, sig)

        monkeypatch.setattr(psutil.Process, "send_signal", send_signal)
    monkeypatch.setattr(subprocess.Popen, "wait", wait)
    monkeypatch.setattr(harness, "_CANCEL_GRACE_SECONDS", 0.5)
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        error_type = KeyboardInterrupt if cancellation == "interrupt" else subprocess.TimeoutExpired
        with pytest.raises(error_type) as caught:
            harness.launch([sys.executable, process_cli, mode, tmp_path],
                           tmp_path / "out", tmp_path / "err", stage_timeout)
        assert caught.value is original_errors[0]
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
        assert unrelated.poll() is None
        pids = [int(pid) for pid in (tmp_path / "pids").read_text().splitlines()]
        assert len(pids) == (3 if mode in ("late", "nested") else 2)
        for pid in pids:
            try:
                assert psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                pass
        if mode == "cooperative" and cancellation != "signal_error":
            assert (tmp_path / "cleaned").exists()
        if mode in ("abandon", "late"):
            assert (tmp_path / "interrupted").exists()
        assert "private-stdout" in (tmp_path / "out").read_text()
        assert "private-stderr" in (tmp_path / "err").read_text()
        assert capsys.readouterr() == ("", "")
        assert all(stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o600
                   for name in ("out", "err"))
    finally:
        signal.signal(signal.SIGINT, previous)
        unrelated.kill()
        unrelated.wait(timeout=5)


def test_launcher_preserves_exit_code_argv_and_private_logs(tmp_path, capsys):
    code = ("import os, sys; print(sys.argv[1]); "
            "print('private-error', file=sys.stderr); "
            "assert sys.path[1:3] == os.environ['PYTHONPATH'].split(os.pathsep); "
            "sys.exit(7)")
    assert harness.launch([sys.executable, "-c", code, "private argument with spaces"],
                          tmp_path / "out", tmp_path / "err", 5) == 7
    assert (tmp_path / "out").read_text() == "private argument with spaces\n"
    assert (tmp_path / "err").read_text() == "private-error\n"
    assert capsys.readouterr() == ("", "")
    assert all(stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o600
               for name in ("out", "err"))


def metadata(name, version, requirements=()):
    filename = f"{name}-{version}-py3-none-any.whl"
    return {"info": {"name": name, "version": version, "requires_python": ">=3.10",
                     "requires_dist": list(requirements)}, "urls": [{"filename": filename,
                     "url": "https://files.pythonhosted.org/packages/" + filename,
                     "digests": {"sha256": "a" * 64}}]}


@pytest.fixture
def base_lock():
    return {"source_environment": {"python_full_version": "3.13.15", "python_version": "3.13",
            "sys_platform": "linux", "platform_machine": "x86_64"}, "packages": [
            {"name": "torch", "version": "2.11.0+cu130", "url": "unchanged-torch", "sha256": "b" * 64},
            {"name": "transformers", "version": "5.20.1", "url": "unchanged-tf", "sha256": "c" * 64}]}


@pytest.mark.parametrize("profile", locks.PROFILES)
def test_lock_derivation_preserves_base_and_torch(base_lock, profile):
    original = copy.deepcopy(base_lock)
    result = locks.build(base_lock, profile, lambda n, v: metadata(n, v))
    assert result["status"] == "prepared"
    assert base_lock == original
    lock = result["lock"]
    assert lock["profile"] == profile
    assert next(p for p in lock["packages"] if p["name"] == "torch") == base_lock["packages"][0]
    assert lock["gpu_performance_verified"] is False
    name, version = locks.PROFILES[profile]
    assert next(p for p in lock["packages"] if p["name"] == name)["version"] == version


@pytest.mark.parametrize("requirement", ["tokenizers>=0.99", "torch<2", "transformers>6"])
def test_lock_conflict_never_autoupdates(base_lock, requirement):
    def fetch(name, version):
        return metadata(name, version, [requirement] if name == "gliclass" else [])

    result = locks.build(base_lock, "team-gliclass", fetch)
    assert result["status"] == "not_ready" and "lock" not in result
    assert base_lock["packages"][0]["version"] == "2.11.0+cu130"


def test_nandi_reverse_dependency_conflict(base_lock):
    base_lock["packages"].append({"name": "sdk", "version": "1.0"})

    def fetch(name, version):
        return metadata(name, version, ["transformers>=5.20"] if name == "sdk" else [])

    result = locks.build(base_lock, "team-nandi", fetch)
    assert result["status"] == "not_ready"
    assert result["issues"][0]["dependency"] == "transformers"


def test_lock_rejects_untrusted_wheel_host(base_lock):
    def fetch(name, version):
        value = metadata(name, version)
        value["urls"][0]["url"] = "https://private.invalid/wheel.whl?token=secret"
        return value

    with pytest.raises(ValueError):
        locks.build(base_lock, "team-gliclass", fetch)
