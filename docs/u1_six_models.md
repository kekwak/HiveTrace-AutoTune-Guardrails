# Six-model operational harness

GPU acceptance is **partial**; see the [six-model results](../results/u1_handoff/2026-12-10-six-models/README.md).
GLiGuard passed the full reference comparison. Lunaris completed the comparison
but was rejected for one verdict change. Both Opir models have grid blockers;
Opir large also has a compile blocker. PromptGuard is access-blocked, and
Nandi's environment is not ready.
CPU harness tests use command fixtures and real subprocess-cleanup fixtures,
not model inference.
No new measurement protocol, package installation, cloud API, or provisioning is
part of this harness. Existing runners remain responsible for pinned environment
validation, model loading, correctness, measurement, and artifact integrity.

## Run

From the checkout, with the coordinator-supplied baseline configs and prepared
environments/data already present:

```bash
/path/to/coordinator-env/venv/bin/python tools/run_six_models.py --output /workspace/six-models-run-001 --budget-seconds 7200
```

The coordinator interpreter needs `psutil==7.2.2`, already present in the RTX
lock, to track owned descendant processes across separate sessions. This does
not replace the per-model interpreter selected below.

The default sequence is `promptguard`, `gliguard`, `opir_multilang`, `opir_large`,
`lunaris`, `nandi`, using `configs/v4/NAME.json`. Select a subset with `--models`
or an alternate config directory with `--config-dir`. The config's absolute
`environment` selects its `venv/bin/python`; there is no environment replacement,
CPU runtime fallback, batch/dtype reduction, rule removal, or credential precheck.
Normal access mechanisms of the existing CLI apply; no rigid token requirement
is added. No Runpod API credentials are read or required.

Each model runs `guardrail-tuner plan`, `tools/benchmark.py preflight`,
`guardrail-tuner eval`, then `guardrail-tuner report --debug` in subprocesses.
The explicit budget is seconds for the entire sequential run, including planning
and reporting. Each stage receives the remaining timeout; runner configs are
capped by both that remainder and the original configured timeout. A stage
timeout interrupts the CLI so its existing worker cleanup can run, even when the
coordinator inherited an ignored SIGINT (for example, under `nohup`). After a
20-second grace, remaining owned descendants, including separate-session
workers, are killed with PID-reuse checks. Teardown can outlast the measurement
budget; no new stage starts after exhaustion.

An empty rule plan bypasses candidate evaluation and uses the existing
`tools/benchmark.py run --mode baseline` behavior through a baseline-only config.
A complete smoke proving every requested rule is skipped/already active in every
observed scope of every required cell takes the same baseline-only branch.
Missing cells or rule evidence, failed smoke, or missing contracts block that
model; other models continue while budget remains. No failed smoke is relabeled
as a baseline success. Partial measurement still attempts an offline report.

## Artifacts And Privacy

Use a new output directory each time; existing directories and symlink outputs
are rejected. `status.json` records fixed diagnostic codes, stage outcomes, and
log/result paths, never raw exception messages. Each model has immutable input
and execution snapshots, stdout/stderr logs, and the existing runner's results.
The offline JSON report is `NAME/report.stdout.log`; the original runner status,
reports, and archives remain in their result directories.

The output directory is private (0700); harness snapshots/logs/status are 0600.
Executable snapshots and raw subprocess logs may contain private configuration
or upstream diagnostics: keep the entire directory local and do not publish it.
This is not a log scrubber. The harness never prints raw logs, exceptions, input
records, or credentials. Public console output contains only fixed model names,
branches, and diagnostic codes. A completed operational run is not a GPU speed
or quality acceptance claim; inspect the existing offline report.

## Separate Lock Profiles

```bash
python tools/build_six_model_locks.py --output /workspace/six-model-locks-001
```

The source is `env/team_rtx.lock.json`; it is never overwritten. New files use
`team_gliclass.lock.{json,txt}` (`team-gliclass`, GLiClass 0.1.22) and
`team_nandi.lock.{json,txt}` (`team-nandi`, Transformers 5.4.0). Only the named
package may be added/replaced; Torch/CUDA artifacts and every other base package
remain unchanged. The coordinator integrates these profile names in environment
core; this script does not install or activate profiles.

The builder requires `packaging`. It reads public PyPI release metadata and wheel
SHA-256 declarations, checks Python/dependency markers including activated extras
against Linux/CPython 3.13 base metadata, and checks reverse dependencies. Missing
packages, incompatible pins, absent public metadata/wheels, or unavailable hashes
produce `not_ready`, not automatic upgrades. Non-PyPI base artifacts remain
trusted base inputs; public metadata is not an installed-wheel or GPU check.
No wheels are installed and no base lock is modified. Installation/GPU
verification are separate from dependency resolution; the installed profile's
allowlisted [receipt](../results/u1_handoff/2026-12-10-six-models/environment.json)
records 98 exact artifacts and a passed CUDA primitive check.

Coordinator-reported live metadata resolution: `team-gliclass` is prepared;
`team-nandi` is **not ready**, with `tokenizers` `base_version_conflict` for
Transformers 5.4.0. Preserve this blocker; do not update the base dependency or
activate Nandi automatically. This is still Nandi's blocker; do not interpret
the verified GLiClass environment as Nandi compatibility. Per-model GPU outcomes
are recorded in the results above, not by changing generated lock flags.

The measured GLiClass environment was `/opt/u1-six-gliclass-env`, a transient
container path used after the shared volume hit quota. The network volume keeps
source backup, indexed data and evidence, not a promised persistent `/opt` venv.
Use a fresh environment directory for the next exact-lock deployment.

## CPU Verification

```bash
PYTHONPATH=src:. python -m pytest -q tests/test_u1_six_model_harness.py
```

Tests exercise branch ordering, full-cell blocking, sequential continuation,
budget exhaustion, failures, local privacy boundaries, subprocess cleanup, and
separate lock conflicts using fixtures only.
