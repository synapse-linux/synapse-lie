<!-- SPDX-License-Identifier: MIT -->
# Current-buffer SSM128x128 complete GPU result — R608

The actual complete-operator GPU correctness gate passes. The candidate is
slower in every measured pair and stays private OFF. R584 remains selected;
MTP stays paused. This is an operator measurement, not model PP/TG or task quality.

| Complete projection plus convolution boundary | Parent ms/call | Candidate ms/call | Latency change |
|---|---:|---:|---:|
| M16384/K2560,2048input rows | 4.833445711 | 8.710265050 | +80.208190% |

Eight alternating rounds contain two declared warmups and six measured pairs.
Each arm executes three complete operators on distinct weight banks after equal
24-call conditioning. Events exclude copies, graph construction, oracles and
archive writes. Both order strata regress;no threshold or slow-sample exclusion
is used. The actual captured projection grids are16x64and16x128,with the same
256threads and complete160byte argument frame.

| Round | Status | First arm | Parent ms/call | Candidate ms/call | Latency change |
|---:|---|---|---:|---:|---:|
| 0 | warmup | parent | 4.689119 | 8.764720 | +86.916% |
| 1 | warmup | candidate | 4.764636 | 8.651055 | +81.568% |
| 2 | measured | parent | 4.858167 | 8.463273 | +74.207% |
| 3 | measured | candidate | 4.826888 | 8.782012 | +81.939% |
| 4 | measured | parent | 4.838235 | 8.839851 | +82.708% |
| 5 | measured | candidate | 4.826888 | 8.685041 | +79.930% |
| 6 | measured | parent | 4.850461 | 8.833090 | +82.108% |
| 7 | measured | candidate | 4.800035 | 8.658322 | +80.380% |

[Every timing sample](SSM-Q8-TILE128-COMPONENT-R608-SAMPLES.csv).

## Numerical, graph and artifact evidence

The exact R607 numerical object is linked without recompilation. All26functions
of its actual loaded module match the frozen complete image. The native buffer
parent and candidate bind to their expected symbols,actual grids,all argument
values and dependency edges. The new row-grid reader verifies actual geometry
before sharing the old ABI oracle;retained graph logs are not rewritten.

Eleven eager/tail/replay cases compare22complete output-array pairs with44FP64
witness pairs,guards and required stores;three changed-input graph replays pass.
All22one-bit array defects are rejected. Eight timed rounds also compare48full
array pairs to retained references. Three actual graphs bind16nodes/13edges/
152argument values. The original full-array/FP64/timing helpers remain literal.
Nine CPU CTest groups,60method negatives and20fresh-state negatives pass.

Original Q8_0 codes/scales,F16 reconstruction,K16/F32 arithmetic and full
convolution/history/tail handling remain. No quantization or model change occurs.
The smaller tile's224reserved VGPR/36KiB LDS do not establish useful occupancy.
Its doubled activation instruction payload was charged before testing. That is
compatible with the observed loss,but without per-kernel closure/counters it
is not a proven physical-DRAM or timing-cause attribution. No hardware ceiling
or fitted context selector follows. No unchanged model retry is scheduled.

## Closure and scope

Fixture,masked preflight,frozen independent review and driver all exit0.
All32artifact hashes verify,including a separate exact saved CPU replay on .157
after two external retirement scans.31small artifacts are collected locally;
the original full-array archive stays remotely with its SHA. No local full-array
copy is claimed. Scans find owned PID/start/groups absent,KFD empty,unchanged
model metadata and exact boot/registry/strong/release links. They precede CPU
replay;no later scan or present remote-idle claim is implied.

Remote CPU/GPU peaks76.625/58.000C,CPUlimit100C.
Locks/ports are owner-waived and none are claimed checked. No remote build,
install,tuning,model payload hash,conversion,foreign cleanup or future grant.
Both selected bench/server hashes remain unchanged. No owned GPU job remains.

Strong`396852085a35eed9ab86ab84367cd261cdb03f80457e0b6ff950e3939f11f1d4`;release`acfe026a72666781acfafa5b6be75c49f3ebf552b9a8fe0102226fda3bad75a4`.
[Result receipt](../../../../../development/validation/qwen-ssm-q8-tile128-component-2026-10-30.json).
