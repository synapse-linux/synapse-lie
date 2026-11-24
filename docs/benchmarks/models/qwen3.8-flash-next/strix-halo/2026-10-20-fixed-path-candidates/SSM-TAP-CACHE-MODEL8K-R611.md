<!-- SPDX-License-Identifier: MIT -->
# SSM coefficient reuse: actual original-model corpus-walk R611

The original-model functional gate passes. The small PP aggregate positive
is retained as evidence, but a model speedup is not established: the two
ordering comparisons have opposite signs and the8K mean regresses. Keep the
candidate private; R584 remains selected. MTP stays paused.

| Context | Parent PP | Candidate PP | PP change | Parent AR | Candidate AR | AR change |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 1699.227 | 1700.283 | +0.062178% | 27.70525 | 27.72283 | +0.063452% |
| 4K | 1591.483 | 1591.916 | +0.027212% | 27.73490 | 27.71787 | -0.061416% |
| 6K | 1568.528 | 1569.775 | +0.079543% | 27.75897 | 27.75673 | -0.008100% |
| 8K | 1565.825 | 1563.498 | -0.148581% | 27.73752 | 27.73330 | -0.015237% |

Rates are tok/s. Same-binary aggregate over all measured frontiers:
PP 1604.473649 to1604.533526
(+0.0037319%); ordinary AR
27.734148 to27.732671
(-0.0053258%). These are actual unprofiled
model measurements, separate from R610's complete-operator milliseconds.

| Run | PP tok/s | AR tok/s |
|---|---:|---:|
| control-a | 1605.546007 | 27.720798 |
| candidate-a | 1603.476486 | 27.788173 |
| candidate-b | 1605.591960 | 27.677390 |
| control-b | 1603.402722 | 27.747511 |

PP paired curve changes are-0.128898%
and+0.136537%; AR paired changes
are+0.243050% and
-0.252711%. There is no minimum-gain
floor, slow-sample exclusion, or fitted context cutoff. All24 unprofiled
frontiers, including the two declared process-warmup walks, remain in the
[complete sample table](SSM-TAP-CACHE-MODEL8K-R611-SAMPLES.csv).

## Fixed model protocol and actual caller proof

Original Qwen3.8 Flash-Next Q2, fixed physical token IDs, C1 AR/noMTP:
`--suite corpus-walk-core --prefill-chunk 2048 --ctx-start 2048 --ctx-max 8192
--step-incr 2048 --gen-tokens 128 --users 1 --warmups 0 --repetitions 1
--ctx-alloc 262273 --rope-scaling yarn2 --ignore-eos --kv-live-session-cache off
--kv-cache-ram-mb 0 --restore auto`.
Frozen token/output paths and the existing snapshot/reset policy are identical
to R600. Two8K/TG1 traces validate actual selection before two process-warmup
walks and the measured control/candidate/candidate/control sequence. Both arms
use the same captured executable, path, GPU module and process-lifetime policy;
only `LIE_DIAG_SSM_TAP_CACHE=0/1` differs. Model payload remains read-only and is
never hashed for this window.

The immutable R609/R610 numerical object is reused without kernel compilation.
One host C ABI symbol is renamed and an actual direct caller plus a C17 selector
are linked into the common model/core archives used by bench and server. All25
native GPU functions/full metadata, all12 retained native host bodies and the
other35 complete GPU images stay exact. The selector admits only the measured
2048-row M16384/K2560 original-Q8 envelope, with valid native buffer plan,
alignment and disjoint checked spans. AR, tails and other shapes retain native
fallback; a selected candidate error never retries the native numerical path.
Ten CPU tests, including ASan/UBSan/LSan, exercise the actual caller;205 method
refusals and21 fresh-state refusals pass.

The actual candidate trace reaches144 target calls,36 per2048-token chunk,
with native block256/grid16x64. Other kernel counts/geometries and ordinary AR
counts match after the declared target renaming. The entire loaded target
module matches its frozen image in both roles. Every physical prefix and the
full128 output-ID sequences agree with the retained reference; this is not a
task-quality gate or a general numerical-quality claim.

## Diagnostic interval closure and interpretation

The two profiles close the complete signed kernel/union/overlap/gap/span
ledger with zero residual. Target SSM projection sum changes by
-0.958804ms across four chunks; full prefill
kernel sum changes by+12.870021ms and span by
+8.467368ms. Unchanged families also vary. Do not call
the trace's target saving the model speedup, nor identify DRAM bandwidth,
occupancy or a physical cause from static load counts. The complete
[signed profile ledger](SSM-TAP-CACHE-MODEL8K-R611-PROFILE.json) retains all
counterevidence. Throughput comes exclusively from the unprofiled walks above.

All8 model commands, masked preflights, frozen review and driver exit0.
All148 collected hashes verify, with an independent exact saved CPU replay.
Two external scans find owned PID/start/groups absent, KFD empty and exact
boot/model-stat/registry receipt links. Scans precede CPU replay; no later scan
is claimed. CPU/GPU peaks are84.500/77.000 C, CPU limit100 C.
Locks/ports are owner-waived, with none claimed checked. No remote build,
install, tuning, conversion, foreign cleanup or future grant occurs.

Next: Keep the small positive component/model aggregate as a retained private candidate,without a minimum gain floor. Qualify the same OFF/ON prefill route through the complete256K context curve with unchanged AR guard before any context-specific or normal-default admission. No unchanged short8K retry or post-hoc cutoff. R584 remains selected;MTP stays paused;2300PP/37AR and broader P01/P05/E/F remain open.

Strong SHA256 `e53b0be786ee800509135387eb034681701709754a2d3dd45087023f32120bb0`.
Release SHA256 `4a6b09a012ad5c194c73c24693ea5ab92aa0303f22f3e6b87e8adb5667e65ee0`.
[Result receipt](../../../../../development/validation/qwen-ssm-tap-cache-model8k-2026-10-30.json).
