<!-- SPDX-License-Identifier: MIT -->
# Latest Qwen SSM experiments: actual tests and open gates

Snapshot 2026-10-30, R612 complete closure/replay verified.
"CPU/static" does not mean a GPU experiment was run. PP/AR rates below come
only from unprofiled original-model corpus-walks. Operator milliseconds measure
the complete isolated GPU operator and cannot be read as model tok/s.

| Item | Actual GPU test | Performance result | Status |
|---|---|---|---|
| R608 current-buffer128x128 tile | Full arrays/FP64/tails/history/changed graphs pass | 4.833446 to8.710265 ms, +80.208% latency | Slower, private OFF |
| R610 original F32 coefficient reuse | Full arrays/FP64/tails/history/changed coefficients and activations/loaded image pass | 4.801884 to4.776092 ms, -0.537135% latency;5/6 pairs improve | Small component benefit retained |
| R611 same candidate, original model2K–8K | Two diagnostic profiles, two warmups, four ABBA walks all exit0 | PP1604.473649 to1604.533526 (+0.003732%);AR27.734148 to27.732671 (-0.005326%) | Opposite order signs; broad model gain not established |
| R612 same candidate, original model2K–256K | All8 commands/review/replay pass;148 hashes/two external scans pass | PP1385.430794 to1384.561526 (-0.062744%);AR26.563698 to26.615366 (+0.194508%) | Complete;PP loses in both orders,candidate private |
| R613 argument/operand intake | No GPU run; no new kernel introduced | No performance claim | Eight CPU decoder negatives and full-object static audit pass |
| R614 F16 activation buffer addressing | Not run on GPU | No performance claim | Five CPU/sanitizer tests and four HIP compile-time refusals pass; GPU numerical/timing gates pending |
| R615 complete qualifier for R614 | Not run on GPU | No performance claim | Exact R614 numerical object linked;11 CPU/sanitizer tests,60 method and20 live-state controls pass; ready for a fresh R615 freeze/admission |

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

R612's driver23745 is complete. [All128 context means and all768 samples](SSM-TAP-CACHE-MODEL256K-R612.md)
are published.25 PP context means improve,10 in both pairs;all128 AR means rise,
with unchanged AR dispatch. No causal AR claim or default promotion follows.
Control PP at2K/128K/256K is1695.914/1375.627/1279.250;the old800collapse does not
recur. Keep every earlier small positive and current counterexample.

The R614 numerical object is linked into R615's full-array qualifier. R615 is
not yet frozen/admitted and has no GPU numerical/timing result or model/default
admission. It must pass fresh live gates against R612's actual verified release.
R584 remains selected;MTP stays paused.
