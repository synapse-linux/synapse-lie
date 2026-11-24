<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 AR weight-address GPU result — R605

The actual GPU correctness gate passes. The buffer-address candidate is slower
for both reached shapes and stays OFF. R584 remains selected; MTP stays paused.
This is a full-operator measurement, not a model PP/TG or task-quality result.

| M, K=2560 | Native ms/call | Candidate ms/call | Latency change | Favorable pairs |
|---:|---:|---:|---:|---:|
| 16384 | 0.191583978 | 0.194715401 | +1.6345% | 0/12 |
| 13312 | 0.156626619 | 0.158863499 | +1.4282% | 0/12 |

Each shape has 14 alternating AB/BA rounds: two declared warmups and 12 measured
pairs. Every arm times 96 complete calls using three distinct weight banks and
eight equal conditioning graph replays. All samples, including warmups, remain
in [the CSV](Q8-AR-WEIGHT-ADDRESS-R605-SAMPLES.csv). Candidate latency increases
in both order strata for both shapes; none of the 24 measured pairs improves.
No gain threshold, context cutoff or unchanged full-model retry is used.

The exact retained R603 numerical object is linked without recompilation. Its
whole 97-function image is verified in the executable and in loaded storage.
Original 34-byte Q8_0 weights, Q8_1 inputs, DP4A, F32 products, ordered FMA,
butterfly and barrier remain. The candidate adds no quantization or mirror.
Static 182 versus 175 packets is compatible with the observed cost but does not
prove its cause; no bandwidth ceiling or occupancy claim follows.

GPU checks include eight integer transport cases, 2,624,000 packets and all
65,536 scale bit patterns per case, four source alignments at both shapes,
complete guards and last-row addresses. The numerical fixture checks 103 full
output pairs, 19 encoded operand cases, 76 FP64 witnesses, 168 timed output
arrays, 21 refused bindings and three changed-input replays. Five actual graphs
bind 14 nodes, nine edges and 42 pointer arguments to the expected symbols.
These synthetic scale patterns are raw bits; they are not model quality tests.

Both commands, masked preflights, frozen review and driver exit 0. All 50
artifacts are rehashed and the exact saved full-array review replays on CPU.
Large arrays remain in the owned remote evidence; small proofs are collected.
Two external scans verify owned PID/start/groups absent, KFD empty, unchanged
model metadata and the exact registry/closure/release link. Those scans precede
CPU replay. Locks and ports were owner-waived and were not checked or claimed.
No model payload hash, remote build, install, tuning or foreign cleanup occurs.

[Result receipt](../../../../../development/validation/qwen-q8-ar-weight-address-component-2026-10-30.json).
[Qualifier preparation](../../../../../development/validation/qwen-q8-ar-weight-address-qualifier-2026-10-30.json).
