<!-- SPDX-License-Identifier: MIT -->

# Scalar Q2 panel row-coordinate result — R565

Complete GPU parity passes. The row-coordinate panel consumer still loses to
the matched original row-major control in all12 measured pairs,both orders.
The normal native decoder/uploader remains selected.

| Matched resident synthetic consumer | Mean microseconds per call |
| --- | ---: |
| Original row-major | 44.225359 |
| Row-coordinate lossless panel | 45.766708 |
| Candidate latency change | +3.485216% |

[All14 pairs](Q2-PANEL-ROW-COMPONENT-R565.csv),including two declared warmups,
are retained. Every arm executes4replays of a complete48bank graph after two
conditioning graphs. Banks cover480distinct expert IDs in a512expert tensor;
ten slots,M2560,physicalK768/logicalK640,inputQ8stride32. Allocation,upload,
packing and CPU checks are outside resident-consumer timing. This is not a
model PP/TG measurement or a startup-amortization result.

Only weight address preparation changes:encode the original row/expert before
the unchanged Kloop. Original code/scale/half2 addresses,Q2/Q8 dot arithmetic,
reduction order,tails and inactive stores remain. Static native/prior-panel/
row-coordinate packets473/527/515,VGPR78/79/83;all LDS/scratch/spills/barriers0.
Allthree complete loaded images match the frozen fixture,including unchanged
integer pack. The old panel's R563 timing is historical,not a third matched arm;
do not infer its causal speed difference from these separate windows.

All729complete F32 pairs,including672timed pairs,match bit-for-bit. Independent
encoded FP64 replay covers4560witnesses and physical padding,asymmetric headers,
zero/extreme/sparse inputs,empty/mixed slots and expert/panel boundaries. Full
guards pass;four refused enqueues preserve output. Three captured refreshes
change activations,route order and original code words;99nodes/96edges/1374raw
arguments are verified. Complete source/panel bytes and retained output EOF are
checked by the frozen reader and an identical independent CPU replay. Actual
device faults and original-model quality were not assessed.

R559's reproducible short-prefill positive remains retained. P03single-layout
admission still needs a consumer without this measured penalty,other reached
Q2consumers and shared source/graph/plan ownership. Model duplicated bytes
removed=0;the experimental mirror remains15,854,469,120bytes. The address-axis
instance is resolved;an unchanged model retry is not justified. R509/R520 and
MTPpause remain. Physical bandwidth and the remaining penalty's cause are
unmeasured;static instruction reduction alone does not admit a variant.

Fixture,preflight,frozen review,driver,collection and exact CPU replay exit0;
30artifact hashes verify. Sampled CPU/GPU peaks75.250/50.000C,CPUlimit100C.
Strong `14f07c8990510a5891c3c313b78955ff14c75c8676d95259e010f8d188f919cd`,release `7abf873fa84618e211249a9f5bb3d41f12f429ffc3709a76e591b908c26f0aa9` at
2026-10-29T09:56:14.220780+00:00. Two external owned PID/start/group scans and KFD are
empty;boot/modelstat/registry links match. Leases=[]under ownerwaiver;no lock
or port verification claim. No own job/waiter/reservation/futuregrant remains.
Raw arrays remain hash-bound remotely;all29nonraw artifacts are archived locally.
