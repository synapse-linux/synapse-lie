<!-- SPDX-License-Identifier: MIT -->
# Latest Qwen SSM experiments: actual tests and open gates

Snapshot 2026-10-30, R612 observation `20261030T122356544863Z`.
"CPU/static" does not mean a GPU experiment was run. PP/AR rates below come
only from unprofiled original-model corpus-walks. Operator milliseconds measure
the complete isolated GPU operator and cannot be read as model tok/s.

| Item | Actual GPU test | Performance result | Status |
|---|---|---|---|
| R608 current-buffer128x128 tile | Full arrays/FP64/tails/history/changed graphs pass | 4.833446 to8.710265 ms, +80.208% latency | Slower, private OFF |
| R610 original F32 coefficient reuse | Full arrays/FP64/tails/history/changed coefficients and activations/loaded image pass | 4.801884 to4.776092 ms, -0.537135% latency;5/6 pairs improve | Small component benefit retained |
| R611 same candidate, original model2K–8K | Two diagnostic profiles, two warmups, four ABBA walks all exit0 | PP1604.473649 to1604.533526 (+0.003732%);AR27.734148 to27.732671 (-0.005326%) | Opposite order signs; broad model gain not established |
| R612 same candidate, original model2K–256K | Both profiles, both full warmups and control-a exit0;candidate-a is running | Four measured full walks not yet complete | Active; no final long result |
| R613 argument/operand intake | No GPU run; no new kernel introduced | No performance claim | Eight CPU decoder negatives and full-object static audit pass |
| R614 F16 activation buffer addressing | Not run on GPU | No performance claim | Five CPU/sanitizer tests and four HIP compile-time refusals pass; GPU numerical/timing gates pending |
| R615 complete qualifier for R614 | Not run on GPU | No performance claim | Exact R614 numerical object linked;11 CPU/sanitizer tests,60 method and20 live-state controls pass; waiting for R612 closure |

R611 unprofiled rates, C1 AR/noMTP, PP2048/chunk2048/TG128, cache off:

| Context | Control PP tok/s | Candidate PP tok/s | Control AR tok/s | Candidate AR tok/s |
|---|---:|---:|---:|---:|
| 2K | 1699.227 | 1700.283 | 27.70525 | 27.72283 |
| 4K | 1591.483 | 1591.916 | 27.73490 | 27.71787 |
| 6K | 1568.528 | 1569.775 | 27.75897 | 27.75673 |
| 8K | 1565.825 | 1563.498 | 27.73752 | 27.73330 |

R611 has148 verified collected hashes, exact saved CPU replay and two external
retirement scans. All outputs/reference IDs and actual candidate dispatch
checks pass. This is not a task-quality claim. All samples/order counterevidence
are in [R611's full report](SSM-TAP-CACHE-MODEL8K-R611.md) and its linked CSV.
[R610 component report](SSM-Q8-TAP-CACHE-COMPONENT-R610.md) retains the complete
operator evidence. [R614 CPU/static preparation](SSM-INPUT-BUFFER-PREPARATION-R614.md)
explicitly lists its open GPU gates.

R612's one live driver remains23745 under frozen plan
`c36156587bc037c327f5647b308b760793eb0bf54656691302dfc597bfc47e86`.
Complete the four measured full-context walks, collect and hash the artifacts,
replay the unchanged reviewer and verify strong closure/release/external scans
before publishing final R612 rates. No concurrent GPU run or restart is added.
The numerical object for R614 is linked into its R615 complete qualifier for a
later separate qualification. R615 is not yet frozen/admitted and has no GPU
result or model/default admission. R584 remains selected and MTP stays paused.
