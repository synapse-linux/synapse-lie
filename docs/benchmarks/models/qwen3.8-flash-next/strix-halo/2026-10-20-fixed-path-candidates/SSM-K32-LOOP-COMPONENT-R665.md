<!-- SPDX-License-Identifier: MIT -->
# R665: complete current-parent SSM K32-loop GPU result

Correctness passes;latency regresses in all six measured pairs and both orders.
The private option remains OFF. No model retry or normal selection follows.

| Complete projection plus convolution boundary | Parent | K32 loop |
|---|---:|---:|
| Mean ms/call | 4.572170000 | 4.727303772 |
| Latency change | reference | +3.393001% |

AB/BA latency changes:+3.130242%/+3.656187%.
Three distinct original-Q8 weight banks,24 equal conditioning calls before
each arm,three full operators per timed arm. Two warmup pairs and every
slower sample remain. Copies/oracles/archiving stay outside GPU events.
These are operator milliseconds,not model PP/TG or task quality.

| Round | Status | First | Parent ms/call | Candidate ms/call | Change |
|---:|---|---|---:|---:|---:|
| 0 | warmup | parent | 4.305559167 | 4.427596100 | +2.834404% |
| 1 | warmup | candidate | 4.544699667 | 4.672109933 | +2.803491% |
| 2 | measured | parent | 4.576085400 | 4.729441333 | +3.351247% |
| 3 | measured | candidate | 4.578178733 | 4.739254633 | +3.518340% |
| 4 | measured | parent | 4.589645400 | 4.706508633 | +2.546237% |
| 5 | measured | candidate | 4.558152533 | 4.732161533 | +3.817534% |
| 6 | measured | parent | 4.561912233 | 4.721401533 | +3.496106% |
| 7 | measured | candidate | 4.569045700 | 4.735054967 | +3.633347% |

The current normal fixed2048 grid is the measured parent. Non2048 controls
use the original dynamic-row path separately;neither fixed2048 kernel is
used to qualify tails. Both arms preserve Q8_0 bytes,F16 reconstruction,
ordered K16/F32 arithmetic,256x128/BK2/8-wave ownership,buffer addressing,
LDS colouring,grid4,convolution/history and the160-byte/12-argument ABI.
Only K32 compiler unrolling differs. This adds no quantization or precision
narrowing. R664's smaller static code and211->210 usedVGPR do not establish
fewer dynamic operations,higher occupancy or speed;the full GPU test rejects
this concrete tradeoff without vetoing the entire SSM family.

All22 full array pairs,44 independent FP64 witness pairs,three changed-input
graphs,48 timed full-output comparisons,guards/stores and25 invalid bindings
pass. Ten private array pairs cover2048 rows;the six other row-count cases
are native controls. Exact graph functions/arguments/edges and the complete
actually loaded29-function module match. Frozen fixture/review/driver0.
All32 artifacts are hash-verified;31 small artifacts are local,the full array
archive remains remote. A GPU-masked CPU replay checks all saved arrays again,
exactly reproduces the frozen result and rehashes all32 artifacts.

Two external scans find ownedPID/start/groups absent,KFDempty,unchanged boot/
model stat and exact registry/strong/release links. They precedeCPUreplay;
no extra later scan or waived-lock/port action is claimed. CPU/GPU peaks
70.750/61.000C;CPUbound100C. Owner-waived
leases=[]/ports=[];no owned job,lease,waiter,reservation or future grant remains.

Local preparation failures remain:a link to an unrelated HC qualification
host lookup,then a missing native layout include,and the native-inventory
gate detecting an uninstantiated template. The corrected boundary retains
all29 device bodies exactly and uses real native enqueue code,without stubs
or extra numerical dependencies. A stale predecessor constant was refused
by the CPU freeze check and corrected before GPU admission. All final3
source/entry/sanitizer CTests,17 qualifier CTests,60 method controls and20
fresh-state/binding controls pass. No remote build,model inference,install,
tuning,conversion,cleanup or normal-default change occurs.

Plan `1d77a2e77dc364a9f4eb57c8ea9472adaab7928657ac0c6d29c45563c0f57add`.
Strong `0fa5acbddf069b4a1f3c3d103606e224d0bcb4225f6b57a7186466c34010016c`.
Release `86b8bd8ece8a376afc0522c5b8b0d39dde3d6d900ec0a0821d01a47b9aad63f7` at `2026-10-31T16:17:30.730446+00:00`.

[Every timing sample](SSM-K32-LOOP-COMPONENT-R665-SAMPLES.csv).
[Current phase attribution](CURRENT-PHASE-COSTS-R663.md).
[Source/build/ISA evidence](SSM-K32-LOOP-PREPARATION-R664.md).
