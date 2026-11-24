<!-- SPDX-License-Identifier: MIT -->
# Native SSM Q8 address variants — R576

Actual original-Q8 SSM numerical body, not the minimal R575 copy probe.
The sole axis is original weight address delivery: native pointer64,
bounded offset32/global load, bounded offset32/buffer load. No packing,
weight mirror, precision change, matrix-order change or B-staging change.
The original projection, four-tap convolution, tails and history stay intact.

All arms retain the original160byte/12argument frame. Matched native64 has
byte-identical complete device instructions to selected native. All24existing
device bodies/fullmetadata and12public host entries are exact to R568.
Seventeen existing preprocessing modes stay token-exact; eight incompatible
qualification combinations refuse. No normal default changes.

| Actual complete shader | VGPR | SGPR | LDS bytes | Scratch bytes | Static packets |
| --- | ---: | ---: | ---: | ---: | ---: |
| native | 220 | 19 | 49152 | 0 | 3877 |
| matched-native64 | 220 | 19 | 49152 | 0 | 3877 |
| global32 | 211 | 21 | 49152 | 0 | 3862 |
| buffer32 | 211 | 23 | 49152 | 0 | 3868 |

All arms keep64WMMA packets and two K-stage CTA barrier sites, with zero
register spills. Global32 genuinely emits scalar-base/32bit lane-offset
weight reads; buffer32 emits eight128bit plus four16bit static buffer-read
sites, including first-stage/lookahead code. These are static sites, not
dynamic load counts or measured DRAM traffic. The reduced register count is
not an occupancy or speed measurement. Buffer setup remains charged.

Four normal/ASan/UBSan/LSan CTests pass: per mode192shape/alignment/arm
bindings,3840pre-enqueue refusals,384sticky failure checks and1,310,720reached
offset expressions against both checked C17 and original64bit oracles.
The initial build exits1on invalid nullptr initialization of the compiler's
opaque resource type. Its exact source/log/exit remain; corrected construction
is eliminated from nonbuffer controls, proven by full native byte equality.
Previously compiled unaffected objects are reused; no repeated accepted test.

GPU numerical/byte-alignment/FP64/graph proof and complete-operator timing
remain pending. Local GPU visibility was masked and CPU stayed below98C.
No .157 action, model run, measured gain or selected/default change occurred.
NormalR509/R520 remain; MTP stays paused. Next is one complete numerical
qualifier for the three actual paths, before any model/default admission.

[Receipt](../../../../../development/validation/qwen-ssm-q8-native-address-preparation-2026-10-29.json).
