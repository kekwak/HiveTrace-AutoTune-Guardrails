"""Test-only CPU boundary doubles and synthetic historical v4 evidence.

Never installed into the CLI venv. The smoke harness copies this into its
disposable model venv, whose startup bootstrap calls install(). No production
feature flag, model download, torch import, or GPU measurement is involved.
"""

import json
import os
from copy import deepcopy
from pathlib import Path

PRECISION = {
    "parameter_dtypes": ["float32"],
    "autocast_enabled": False,
    "autocast_dtype": None,
    "policy": "explicit",
}


def record(event):
    with Path(__file__).with_name("events.jsonl").open("a") as stream:
        stream.write(json.dumps({"event": event, "pid": os.getpid()}) + "\n")


class CPUAdapter:
    def __init__(self, spec, directory):
        if spec["execution"].get("rules"):
            raise ValueError("CPU fixture must not pretend to apply optimization rules")
        self.limit = spec["preparation"]["limit"]
        self.compile_count = 0
        self.metadata = {
            "precision": deepcopy(PRECISION),
            "implementation": "wheel_cpu_fixture",
            "labels": ["safe", "unsafe"],
            "batch_policy": {
                "padding": "longest",
                "padding_side": "right",
                "truncation": False,
                "sort_by_length": False,
                "pad_token_id": 0,
            },
        }
        record("load")

    def index(self, value):
        from u1_benchmark.core import digest
        from u1_benchmark.messages import messages

        content = " ".join(m["content"] for m in messages(value))
        return {"total_tokens": len(content.split()), "input_sha256": digest(content)}

    def request_batch(self, group):
        from u1_benchmark.messages import messages

        record("predict")
        return [
            {
                "label": "unsafe"
                if "unsafe" in " ".join(m["content"] for m in messages(value)).split()
                else "safe"
            }
            for value in group
        ]

    def verify_batch(self, group, expected):
        if [self.index(value) for value in group] != expected:
            raise ValueError("CPU fixture index mismatch")
        return self.request_batch(group)

    def prepare_batch_backend(self, groups):
        pass

    def prove_batch_backend(self, group):
        return {"implementation": "wheel_cpu_fixture"}

    def reject_batch_over_limit(self, group):
        if not any(self.index(value)["total_tokens"] > self.limit for value in group):
            raise ValueError("Expected an over-limit fixture")

    def boundary(self, length):
        return "word " * length, "word " * (self.limit + 1)

    def size(self):
        return {"parameters": 0, "bytes": 0}

    def close(self):
        record("close")


def create(spec, directory):
    return CPUAdapter(spec, directory)


def synthetic_baseline(cfg, output):
    """Replace GPU measurement only; real report readers validate these bytes.

    A single baseline cell has 400 unique synthetic inputs, legacy schedules,
    preflights and constant 10 ms timings. These are not performance results.
    """
    from u1_benchmark.core import digest, sha, write
    from u1_benchmark.v4_config import LEGACY_PROTOCOL_VERSION
    from u1_benchmark.v4_planning import schedule, smoke_plans
    from u1_benchmark.v4_privacy import public_config
    from u1_benchmark.v4_report import build

    record("eval")
    if cfg["mode"] != "baseline" or "candidate" in cfg:
        raise ValueError("Synthetic measurement supports baseline only")
    root = Path(output)
    data = {
        b: [
            {"id": f"{b}-{i}", "index": {"input_sha256": digest([b, i]), "total_tokens": 8}}
            for i in range(400)
        ]
        for b in cfg["buckets"]
    }
    plans = schedule(cfg, data, protocol_version=LEGACY_PROTOCOL_VERSION)
    environment = {"gpu": "synthetic-CPU-only", "packages": {}, "monitor_method": "synthetic"}
    resolved = {
        "schema_version": 4,
        "result_version": 4,
        "protocol_version": LEGACY_PROTOCOL_VERSION,
        "config": public_config(cfg),
        "variant_identities": {"baseline": digest(cfg["baseline"])},
        "source_inventory": {str(Path(__file__).resolve()): sha(Path(__file__))},
        "environment": environment,
        "data_manifest_sha256": cfg["data"]["manifest_sha256"],
        "input_indices": {
            b: [{"id": r["id"], **r["index"]} for r in rows] for b, rows in data.items()
        },
        "schedule": plans,
    }
    write(root / "resolved_run.json", resolved)
    identity = sha(root / "resolved_run.json")
    state = {"status": "completed", "resolved_sha256": identity, "stages": []}

    def add(job, extra):
        path = root / "jobs" / f"{len(state['stages']):05d}"
        job = {**job, "resolved_sha256": identity, "seed": cfg["seed"]}
        write(path / "job.json", job)
        write(
            path / "result.json",
            {
                "result_version": 4,
                "job": job,
                "status": "passed",
                "resolved_sha256": identity,
                "runtime": environment,
                "metadata": {"precision": PRECISION},
                **extra,
            },
        )
        state["stages"].append(
            {
                "path": str(path.relative_to(root)),
                "stage": job["stage"],
                "variant": "baseline",
                "status": "passed",
            }
        )
        return path

    for bucket, rows in data.items():
        for size in cfg["batch_sizes_by_bucket"][bucket]:
            smoke = smoke_plans(rows, size, cfg["seed"])
            preflight = add(
                {
                    "stage": "preflight",
                    "variant": "baseline",
                    "bucket": bucket,
                    "batch_size": size,
                    "bucket_max": cfg["buckets"][bucket]["max"],
                },
                {
                    "plans": smoke,
                    "backend_proof": {"kernels": ["synthetic"]},
                    "aba_passed": True,
                    "over_limit_rejected": True,
                    "boundary_checked": cfg["buckets"][bucket]["max"],
                    "responses": [[{"label": "safe"} for _ in p["ids"]] for p in smoke],
                },
            )
            for plan in plans:
                if (plan["bucket"], plan["batch_size"]) != (bucket, size):
                    continue
                add(
                    {
                        **plan,
                        "stage": "latency",
                        "preflight_path": str(preflight / "result.json"),
                        "preflight_sha256": sha(preflight / "result.json"),
                    },
                    {
                        "setup_seconds": 0,
                        "warmup_seconds": 0,
                        "compile_before": 0,
                        "compile_after": 0,
                        "rows": [
                            {
                                "batch_id": p["id"],
                                **{
                                    k: p[k]
                                    for k in (
                                        "ids",
                                        "input_sha256",
                                        "total_tokens",
                                        "padded_tokens",
                                        "useful_tokens",
                                    )
                                },
                                "latency_ms": 10,
                                "timestamp": i + 1,
                                "scores": [{"label": "safe"} for _ in p["ids"]],
                            }
                            for i, p in enumerate(plan["batches"])
                        ],
                    },
                )
    write(root / "status.json", state)
    result = build(root)
    if result["status"] != "baseline_complete" or not result["complete"]:
        raise ValueError("Invalid synthetic baseline: " + json.dumps(result))
    return result


def install(runtime):
    """Only the disposable model Python calls this at interpreter startup."""
    import sys

    runtime = Path(runtime).resolve()
    if Path(sys.argv[0]).resolve() != runtime / "tools/u1_cli_worker.py":
        return
    sys.path.insert(0, str(runtime))
    from u1_benchmark import v4_adapters, v4_evidence, v4_runner

    # Locked GPU setup and model construction are the only inference doubles.
    v4_evidence.configure_gpu = lambda environment: None
    v4_evidence.check_requested_lock = lambda config: None
    v4_adapters.load_adapter = create
    v4_runner.run = synthetic_baseline
    record("bootstrap")
