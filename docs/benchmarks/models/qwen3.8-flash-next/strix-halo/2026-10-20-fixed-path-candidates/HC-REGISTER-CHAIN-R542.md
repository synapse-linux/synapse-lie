<!-- SPDX-License-Identifier: MIT -->
# Complete HC register-epilogue chain — R542

Decision: numerical qualification passes; the private candidate stays OFF.
The complete producer/injection/down/mix chain regresses in every measured pair.
R509 remains selected and the complete R520 PP2048/TG128 curve is unchanged.
This is a synthetic complete-chain comparison, not model PP/TG or task quality.

## Timings and decision

Three distinct operand/output banks, original 2048-row caller and original
in-place injection/shared half/HC-gate allocations. Each arm receives 24 untimed
conditioning calls followed by 96 timed complete chains. Two warm pairs and six
measured pairs alternate AB/BA. Every warm and slow sample remains included in
the CSV; means below exclude only the two predeclared warm rounds.

| Order | Parent ms/chain | Candidate ms/chain | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| all | 3.384701 | 4.146767 | +22.515006% | 0/6 |
| AB | 3.380338 | 4.152128 | +22.831735% | 0/3 |
| BA | 3.389065 | 4.141406 | +22.199093% | 0/3 |

[All samples](HC-REGISTER-CHAIN-R542-SAMPLES.csv),
[means and ranges](HC-REGISTER-CHAIN-R542-TIMES.csv).

Fewer static barriers did not produce a benefit. R540 keeps the low K16 chain
in registers and publishes only the high chain into the original LDS arena.
Original accumulation, rounded low+high, four ordered mix FMAs, F32 normalization
and F32/F16 stores remain. Static VGPR242 to250, barriers26 to18 and packets3817
to6883 are charged tradeoffs; LDS24576 and zero scratch/spills remain. There was
no internal profile in this scope. These timings do not isolate an occupancy,
coalescing, shuffle, LDS-bank or bandwidth cause. Do not rerun unchanged or add
a model/default caller for this regression. Broader P05 remains open.

## Complete numerical and runtime qualification

All 34 retained records, 272 full GPU pairs, 3128 FP64 summaries, 272 one-bit
and 612 common-mode corruption controls pass. This includes the two actual
guarded HC-gate subviews and complete backing arena, unused gap, shared half
tail, in-place injection, three changed-input graphs, and every timed output.
Actual graphs bind 24 nodes, 296 arguments and 21 edges; 12 invalid enqueues
refuse. Both loaded whole modules match: the observer role named parent is the
combined producer/native/private-mix HC image, and candidate is the unchanged
down image. These role labels are not separate variant modules. R541 linked
images and the selected normal artifacts remain exact; no shader is recompiled.

Frozen reviewer and independent full saved-array CPU replay return identical
results. All 28 artifact hashes are verified before and after replay; 27 local
metadata/image artifacts verify. The 10300420184-byte compressed
archive remains on .157; raw arrays were not downloaded or replaced.

## Ownership and closure

Run `lie-hc-register-chain-20261028-r542`, plan SHA `260bc387e3fa7545eaec71214b93b88900f8521a79bfe1ef73402f338c88c341`. Fixture, frozen reviewer, driver,
external verifier and CPU replay all exit0. Strong `b426d6288ea56b8601e9105094468c1648cd26ad4a89e272aad9fb9dc7caeecb`;
release `dc4d29329c20c9b2d9f58a4a196b514b286fe081c193534fad14a5e9ed495737` at `2026-10-28T22:12:08.760329+00:00`. Two frozen external
post-GPU/pre-CPU-replay scans find owned PID/start/groups and KFD absent;
boot/model-stat/registry receipts match. No extra later scan is claimed. Thermal
peaks in mC: `{"amdgpu/temp1_input": 53000, "k10temp/temp1_input": 73125}`, CPU limit100C.

Leases=[] under owner-waived-five-fds; no waived lock operation or port check
is claimed. No owned GPU work, reservation or future grant remains. No model
inference, payload hash/transfer, conversion, remote build/install/tuning,
foreign cleanup, precision-policy change, MTP resumption or new PP/TG claim.
The 2300PP/37AR objectives and broader HC/Q8/routed/long-context work stay open.
