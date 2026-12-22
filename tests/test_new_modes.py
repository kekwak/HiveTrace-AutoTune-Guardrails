"""Shared JSONL transport regressions retained after removing legacy CLI modes."""

import sys

import pytest


def test_persistent_runner_reuses_process_and_warmup() -> None:
    from guardrail_tuner.jsonl_process import PersistentJSONLRunner

    code = (
        "import json,sys\n"
        "n=0\n"
        "for line in sys.stdin:\n"
        " n+=1\n"
        ' print(json.dumps({"calls":n}),flush=True)\n'
    )
    with PersistentJSONLRunner([sys.executable, "-u", "-c", code], 2) as runner:
        assert runner.run({"text": "warmup"}) == {"calls": 1}
        assert runner.run({"text": "measured"}) == {"calls": 2}
        proc = runner.process
    assert proc.poll() is not None


@pytest.mark.parametrize("failed_start", [1, 2])
def test_persistent_runner_reaps_child_if_thread_start_fails(monkeypatch, failed_start):
    import subprocess
    import threading

    from guardrail_tuner.jsonl_process import PersistentJSONLRunner

    popen = subprocess.Popen
    start = threading.Thread.start
    children = []
    starts = 0

    def spawn(*args, **kwargs):
        child = popen(*args, **kwargs)
        children.append(child)
        return child

    def limited_start(thread):
        nonlocal starts
        starts += 1
        if starts == failed_start:
            raise RuntimeError("thread quota exhausted")
        return start(thread)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(threading.Thread, "start", limited_start)
    try:
        with pytest.raises(RuntimeError, match="thread quota exhausted"):
            PersistentJSONLRunner(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                timeout=30,
                diagnostic_sink=lambda record: None,
            )
        (child,) = children
        assert child.returncode is not None
        assert all(pipe.closed for pipe in (child.stdin, child.stdout, child.stderr))
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


def test_persistent_runner_timeout_closes_process() -> None:
    from guardrail_tuner.jsonl_process import PersistentJSONLRunner

    runner = PersistentJSONLRunner([sys.executable, "-u", "-c", "import time; time.sleep(3)"], 0.05)
    with pytest.raises(ValueError, match="TimeoutExpired"):
        runner.run({"private": "do not log"})
    assert runner.process.poll() is not None
    runner.close()


def test_persistent_runner_rejects_bad_json_and_early_exit() -> None:
    from guardrail_tuner.jsonl_process import PersistentJSONLRunner

    with PersistentJSONLRunner(
        [sys.executable, "-u", "-c", 'input(); print("private", flush=True)'], 2
    ) as runner:
        with pytest.raises(ValueError, match="invalid JSON") as error:
            runner.run({"text": "input"})
        assert "private" not in str(error.value)
    with PersistentJSONLRunner([sys.executable, "-u", "-c", "input()"], 2) as runner:
        with pytest.raises(ValueError, match="closed stdout"):
            runner.run({"text": "input"})
