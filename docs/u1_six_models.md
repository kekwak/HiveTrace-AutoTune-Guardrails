# Six-model operational harness

[23 December 2026: release wheel on RTX 5090](../results/u1_handoff/2026-12-23-release-v010.md).
The batch=1 rerun covers PromptGuard and both Opir models, not their full grids.
All four candidate cells that previously ran out of memory during graph preparation
reached measurement with U1 active. This does not establish a speedup in every cell.

[RTX 5090, 15 December 2026: v6 results and OOM evidence](../results/u1_handoff/2026-12-15-v6/README.md).
Seven of 20 cells passed; no candidate passed its entire grid.
GLiGuard and Lunaris were not rerun.

Historical GPU acceptance (v5) was **partial**; see the [six-model results](../results/u1_handoff/2026-12-10-six-models/README.md).
GLiGuard passed the full reference comparison. Lunaris completed the comparison
but was rejected for one verdict change. In that run both Opir models had grid
blockers; Opir large also failed SDK-level compile. PromptGuard was access-blocked.
These historical outcomes are not reassessed using v6 criteria.
See the [current instructions](u1_handoff.md#диагностика-одной-ячейки)
for encoder-only compile, environment resolution and diagnostics.
CPU harness tests use command fixtures and real subprocess-cleanup fixtures,
not model inference.
No new measurement protocol, package installation, cloud API, or provisioning is
part of this harness. Existing runners remain responsible for pinned environment
validation, model loading, correctness, measurement, and artifact integrity.

## GPU-проверка 13 декабря 2026

Ограниченная v6-проверка на RTX 5090 подтверждена JSON из локальных архивов;
[сводка и SHA256 свидетельств](../results/u1_handoff/2026-12-13-diagnostics/README.md).
Это не полный benchmark и не новая приёмка всех шести моделей.

- Opir Large: B1/1 baseline/candidate `preflight_passed`; C12/C8/U4/U1 применены
  только к encoder, fullgraph без fallback. Это не compile всего SDK.
- OOM baseline воспроизведён в Opir Large B1/256, B2/128 и Opir multilang B2/128.
  Для Large B2 штатный результат остаётся `inconclusive` (`failure_before_suspect`);
  дополнительный replay первого запроса даёт OOM с очисткой кеша и без неё.
  Причина OOM не доказана; сетка и dtype не уменьшались автоматически.
- Nandi: отдельный lock установлен; native B1/1 и B2/1 прошли preflight.
  Только batch=1, без candidate и измерения ускорения.
- PromptGuard: доступ на машине запуска позволил пройти 16/16 preflight-стадий
  baseline/candidate в восьми ячейках. Baseline прерван (`KeyboardInterrupt`),
  `incomplete` / `stage_ledger_incomplete`; это не reference.
- GLiGuard и Lunaris не перезапускались; исторические v5-статусы неизменны.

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
or an alternate config directory with `--config-dir`. For this checkout harness,
copy each config and set `environment` to the absolute directory of the prepared
environment, not a shipped `/workspace/u1-six-*` placeholder. Preflight opens
`<environment>/venv/bin/python` directly. The CLI resolves shipped placeholders
to its managed cache, and this harness calls `eval` without `--setup-env`.
With a placeholder, preflight can therefore succeed while evaluation fails
because its managed environment is missing. The [installed CLI](cli-guide.md)
can instead create managed environments with `--setup-env`.

There is no CPU runtime fallback, batch/dtype reduction, rule removal, or credential precheck.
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

For Nandi, C12 is now excluded: the [v6 run](../results/u1_handoff/2026-12-15-v6/README.md)
exceeded the verdict tolerance in all four cells. With no remaining rules,
planning reports `no_applicable_rules`. A historical plan still permits
`run` or `serve --variant baseline`, but not execution of the excluded candidate.
The historical results are unchanged.

PR #24, merged 20 December 2026, makes prepared CUDA graphs share a pool and a
stream within one `TensorPath`, not across models or processes. Each call
replays only its own graph and copies outputs before the next replay, as required
for [independent inference graphs](https://docs.pytorch.org/docs/2.11/notes/cuda.html#sharing-memory-across-captures).
Preparation prioritizes larger shapes; the measurement order remains unchanged.
[RTX 5090 replay checks](../results/u1_handoff/2026-12-20-graph-replay.md) prepared
all shapes in the four previously failing batch=1 candidate cells. This was not
a timing run and does not remove the separate Nandi C12 verdict-drift exclusion.
Skipping U1 at batch>1 is team integration policy, not a CUDA Graphs restriction.

An empty rule plan bypasses candidate evaluation and uses the existing
`tools/benchmark.py run --mode baseline` behavior through a baseline-only config.
A complete smoke proving every requested rule is skipped/already active in every
observed scope of every required cell takes the same baseline-only branch.
With v6 a verified cell OOM at smoke permits collection of the regular baseline.
Only that baseline can grant exclusions. A candidate smoke OOM in a cell supported
by baseline blocks search and is recorded as a smoke regression, not a timing.
Missing cells or rule evidence, other smoke failures, or missing contracts block that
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

For new runs follow the [v6 resolver and reindex instructions](u1_handoff.md#свой-lock-и-подготовка-входов).
The Nandi spec explicitly permits changing Transformers and tokenizers together.
The Linux CPU tokenizer check matched the archived index and both ID lists.
Do not start inference without a resolved lock and verified installation.

### Historical single-package builder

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

Historical single-package metadata resolution prepared `team-gliclass`, but
`team-nandi` was `not_ready`: `tokenizers` `base_version_conflict` for Transformers
5.4.0. That historical receipt is unchanged. The separately resolved v6 lock
changes Transformers/tokenizers together; its installation and batch=1 GPU
preflight are recorded in the diagnostic summary above. Neither the old GLiClass
environment nor lock resolution alone proves Nandi GPU compatibility.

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
