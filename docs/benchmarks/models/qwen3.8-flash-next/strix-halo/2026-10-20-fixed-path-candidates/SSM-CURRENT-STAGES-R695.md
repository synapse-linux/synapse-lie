<!-- SPDX-License-Identifier: MIT -->
# R694–R695: current selected SSM stage measurement

Actual GPU execution, independent numerical review, complete saved-array CPU
replay and external retirement pass. This diagnostic observes the current R654
grid4/LDS-colour SSM body. It is not an optimization or a model throughput test.

| Complete synthetic operator | Native | Four-marker diagnostic |
|---|---:|---:|
| GPU ms/call | 4.635507261 | 4.640644811 |
| Observation perturbation | reference | +0.110830% |

The frozen absolute mean 5% and individual-pair 10% perturbation bounds pass.
The maximum clock-calibration slope error is 0.645421% (bound 10%).
All eight pairs, including two warmups, remain in the [timing CSV](SSM-CURRENT-STAGES-R695-SAMPLES.csv).

| Per-wave interval | Median of six round medians, us | Range of round medians, us |
|---|---:|---:|
| First lookahead issue | 0.480914 | 0.440838–0.480914 |
| Remaining K loop through final barrier | 150.716361 | 150.065124–151.207294 |
| Convolution/transpose/store issue | 19.577197 | 19.116321–20.198377 |

The selected loop occupies the longer observed interval. It includes Q8
reconstruction, operand delivery, matrix instructions and waits; these are not
isolated costs. Waves overlap, so intervals cannot be summed into operator
latency or additive percentages. The last marker records store issue, not
global-store completion. [All 19 records and p95 values](SSM-CURRENT-STAGES-R695-INTERVALS.csv)
include tails and all timing rounds. Each timing record is the final call of a
three-call graph; GPU events include all three complete operators. R619's
pre-grid4 observation remains historical and is not substituted for this result.

## Actual tests and rejected preparation

- 22 complete array pairs are bit-exact; 44 independent FP64 witnesses pass.
- Three changed-input/coefficient graph replays, 122880 coefficient values,
  48 timed full-output comparisons, guards and 22 invalid bindings pass.
- The actual 31-function loaded image and graph functions/arguments/edges pass.
  All 28 native functions and complete metadata remain exact.
- Nine source/sanitizer CTests, three composition checks, 20 qualifier CTests,
  60 method controls and 20 fresh-state controls pass.
- 38/38 artifact hashes and the exact saved full-array CPU replay pass.
  37 metadata artifacts are local; the full raw arrays remain retained remotely.

The initial eight-marker diagnostic spills: its fixed-grid function uses 1052
scratch bytes with 382 VGPR spills. A separate compiler-anchor experiment also
spills. Both are refused before GPU execution; their source, audits and actual
failures remain. The executed four-marker body keeps the original marker
compiler anchors, zero scratch/spills, 48 KiB LDS and 64 static WMMA instructions;
used VGPR is 211 to 212, reserved VGPR stays 248. No inner-loop markers survive.
No hardware occupancy or stall cause follows from these static counts.

Initial local clock-symbol, synthetic reader-identity and qualifier compile-flag
failures are preserved with their actual exits. Their corrections precede the
frozen successful scope. No numerical guard or perturbation bound was relaxed.
The original numerical object is imported unchanged by the final qualifier.

## What remains untested

There is no new original-model PP/TG or task-quality result here. The latest
uninstrumented candidate model test is [R685](OUTPUT-COMPLETE-TILE-MODEL8K-R685.md).
The latest speed candidate is [R693](SSM-B-LOOKAHEAD-COMPONENT-R693.md): +4.342859%
complete-operator latency, private OFF. Normal R654 and canonical model rates
remain unchanged. Inner-loop reconstruction versus WMMA cost is still unresolved;
an eight-marker failed build does not close it.

Use the qualified current R695 loop observation to audit Q8 reconstruction, operand delivery and WMMA reuse within the selected SSM loop before one distinct candidate. The four outer marks do not split those costs; the eight-mark spilling instrument was not run. Keep R693 lookahead OFF, normal R654 selected and MTP paused; no unchanged retry or model speed claim from diagnostic clocks.

## Closure

Plan `de6776c8383a6ffb9d62785c4e8cbfd56adf5e5f2dba3a50886829bca97bb3d1`.
Strong `33463e97fd2ffd54d1bbd3a1088e041d052b8691c6336df44f7c3724a645d0db`.
Release `af351b9ecbf67eba2a5bcf2308a17c173dc90b975a551e282345de511a399527` at `2026-10-31T22:40:10.151602+00:00`.

Fixture, reviewer, driver, collector and saved CPU replay exit 0. Two external
scans find owned PID/start/groups absent, KFD empty, unchanged boot/model stat and
exact registry receipt links. Scans precede CPU replay; no later scan is claimed.
Sampled CPU/GPU peaks: 73.375/64.000 C, CPU bound 100 C.
Owner-waived leases/ports are empty; no lock/port action is claimed. No owned job,
waiter, reservation or future grant remains. No remote build, model hash,
conversion, install, tuning or cleanup occurred.
