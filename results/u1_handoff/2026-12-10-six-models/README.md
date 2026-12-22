# Six Models On RTX 5090

Partial acceptance: one accepted comparison, one rejected comparison, four
reproducible blockers. No labeled quality evaluation or independent replication.
GPU-stage CPU checks: [814 passed, 1 skipped, 447 subtests](cpu-tests.txt).
The skip requires locally cached historical Hive/Shield tokenizer fixtures.
Post-run corrections and their CPU checks are listed separately below; they do
not represent another GPU run.

## Post-Run Verification

Independent result review found two defects: timeout cleanup could leave a
separate-session worker alive, and no-op evidence could hide a rejected result.
Both were corrected; the focused recheck found no remaining material issues.
[Post-run CPU regressions](post-run-cpu-checks.txt): 141 passed, 26 subtests;
four Torch-dependent cases were explicitly excluded from the local tools venv.
Ruff and mypy passed. Both full offline reports retained their original numbers
and statuses. No new GPU execution was performed for these corrections.

## Full Comparisons

One RTX 5090 (32607 MiB), driver 595.112.07; Python 3.13, Torch 2.11.0+cu130,
Transformers 5.20.1, GLiNER2 2.1.0 and GLiClass 0.1.22.
[Installation receipt](environment.json): 98 packages checked against the derived
lock, including artifact SHA256. Baseline and candidate use identical data/plans;
400 unique effective inputs per cell. Design: `unpaired_reference`, result v5.
Intervals are descriptive block bootstraps over three series, not replication.

Times are milliseconds for the **whole batch**, including native preparation
and CPU scores/verdicts. Values are baseline -> candidate.

| Model / cell | p50 ms | p95 ms | p95 reduction | Verdict changes | Result |
|---|---:|---:|---:|---:|---|
| GLiGuard B1/1 | 38.086 -> 7.185 | 55.382 -> 10.788 | 80.5% | 0/400 | reference_pass |
| GLiGuard B1/256 | 1621.238 -> 1159.476 | 1822.385 -> 1283.632 | 29.6% | 0/400 | reference_pass |
| Lunaris B1/1 | 25.201 -> 4.058 | 35.132 -> 5.990 | 83.0% | 0/400 | reference_pass |
| Lunaris B1/256 | 599.542 -> 393.971 | 651.126 -> 435.404 | 33.1% | 0/400 | reference_pass |
| Lunaris B2/1 | 26.165 -> 6.820 | 38.254 -> 10.236 | 73.2% | 0/400 | reference_pass |
| Lunaris B2/128 | 693.079 -> 484.002 | 761.285 -> 522.347 | 31.4% | 0/400 | reference_pass |
| Lunaris B3/1 | 30.413 -> 9.857 | 40.647 -> 14.169 | 65.1% | 0/400 | reference_pass |
| Lunaris B3/64 | 812.541 -> 563.777 | 866.183 -> 600.652 | 30.7% | 1/400 | rejected |

[GLiGuard report](gliguard.report.json): all speed/noise/verdict criteria passed.
Applied rules: C12 projection fusion, C8 relative-position projection cache, U4
compile; U1 CUDA graphs only at batch 1. U1 is explicitly skipped at batch 256.
This is the team's U1 policy, not a CUDA Graphs batch-size restriction.

[Lunaris report](lunaris.report.json): speed and noise criteria passed throughout
the grid, but the **whole candidate is rejected**. B3/64 changes safety UNSAFE ->
SAFE for one BENIGN-injection input (0.25% of 400); repeats are stable. Scores can
change even in zero-flip cells (maximum absolute delta about 0.098). Applied U4,
plus U1 at batch 1; C12 is skipped because separate projections are unavailable.
No rule ablation or quality-preservation claim follows from these results.

## Memory And Preparation

Sampled process GPU peaks in GiB, over latency stages in the warm lifecycle;
these are observed peaks, not guaranteed absolute maxima. Main-series backend
preparation below excludes model loading, preflight/proof and warmup. Full setup,
warmup, Torch allocated/reserved, size and per-series noise are in the reports.

| Model / cell | Peak GiB, baseline -> candidate | Candidate backend preparation, s |
|---|---:|---:|
| GLiGuard B1/1 | 1.59 -> 13.52 | 26.28 |
| GLiGuard B1/256 | 25.72 -> 22.27 | 322.30 |
| Lunaris B1/1 | 0.99 -> 6.86 | 28.43 |
| Lunaris B1/256 | 3.94 -> 4.92 | 168.95 |
| Lunaris B2/1 | 1.00 -> 10.54 | 33.92 |
| Lunaris B2/128 | 4.06 -> 5.19 | 240.98 |
| Lunaris B3/1 | 1.07 -> 20.93 | 42.22 |
| Lunaris B3/64 | 5.06 -> 7.08 | 231.03 |

## Blockers And Provenance

Historical blockers below describe December 10, not the current implementation.
See the [December 13 diagnostics](../2026-12-13-diagnostics/README.md) and
[December 15 v6 results and December 20 update](../2026-12-15-v6/README.md).
These follow-ups do not revise the v5 numbers or statuses above.

- PromptGuard: HF 403/GatedRepoError with the supplied local credential; no GPU
  run. [Input manifest](input-manifest.json) records the blocked preparation.
- Opir multilang: [smoke](opir_multilang.smoke.json) passes candidate cells but
  baseline B2/128 OOMs. No full baseline/search; grid/dtype were not reduced.
- Opir large: [smoke](opir_large.smoke.json) baseline OOM at B1/256 and B2/128;
  candidate fullgraph fails. [Controlled diagnostic](opir-large-compile-diagnostic-full.json)
  locates GLiClass `_create_segment_ids`, `if has_example[batch_idx]` (Tensor
  control flow). No automatic eager fallback or rule removal.
- Nandi: [separate lock resolution](../../../env/team_nandi.resolve.json) is
  not_ready: Transformers 5.4.0 requires tokenizers <=0.23.0, base pins 0.23.3.
  Its CPU index was built under the base stack; that does not validate a new
  Nandi environment. No weights/GPU run or automatic dependency change.

[Lunaris loader diagnostic](lunaris-loader-diagnostic.json) verifies all 138
checkpoint tensors after BF16 cast and finite logits from both heads for single
and padded inputs. Native constructor + strict safetensors restore avoids outer
HF meta initialization; author source/forward remains unchanged.

Raw ZIPs and failed/interrupted attempts are local, not Git-published, under
`benchmark_runs/six-models-20261210`. Both full ZIPs passed SHA256/CRC checks;
offline reports exactly equal their archived and remote reports. Extracted
`gliguard/baseline` and `lunaris/baseline` independently report baseline_complete
and can be used as references when environment/data compatibility checks pass.
The report JSON files alone are not baseline references.
The existing offline `table` command also rebuilt the two complete baselines:
[baseline table](baseline-table.json), two rows and zero omitted inputs.

| Full eval ZIP | SHA256 |
|---|---|
| gliguard/evaluation.zip | `9446ea9c4eae8d2424482565ad07b1b2ac6c8eb25f419a05ec3fc08b7800cf70` |
| lunaris/evaluation.zip | `12b1c27d7a5651ef8ca181ed9ac15901754d27fe138ad8cbf146bf915e17a25c` |

[Operations](operations.json): own Pod EXITED; network volume and original
evidence retained; token files absent. Source-only backup is on the volume.
The measured GLiClass venv lived in `/opt` because the existing 80 GB volume hit
quota during installation. It is not claimed persistent: redeploy the same lock
into a fresh directory before another session. Old environments were untouched.
