<!-- SPDX-License-Identifier: MIT -->
# HC-down stage width: smaller resources, slower operator

The private BK128/one-buffer variant is **not admitted**. It preserves the
selected 64-feature/32-token tile, original F16 operands, both ordered K16/F32
accumulation chains, scale/SiLU and F32/F16 publication. Complete-operator
latency increases **22.279%**, with no favorable pair out of twelve. The selected
normal R223 product is unchanged.

| Complete HC operator, 2048 tokens | Native BK256 / one buffer | Candidate BK128 / one buffer |
|---|---:|---:|
| Mean ms/call | 0.745700916 | 0.911832299 |
| Observed ms/call range | 0.721142690–0.765846650 | 0.885284742–0.935824394 |
| VGPR / SGPR | 138 / 26 | 97 / 24 |
| Static LDS bytes | 50,688 | 26,112 |
| Reported VGPR/SGPR spills / private scratch | 0 / 0 / 0 | 0 / 0 / 0 |
| K stages / dynamic barriers | 40 / 81 | 80 / 161 |
| Prefetched 16-byte operand chunks per thread per stage | 12 | 6 |

Reducing registers and LDS does not establish a speedup or measured occupancy.
The smaller stage adds synchronization and stage-control work, but this test
does not isolate which mechanism causes the regression. Logical input/output
payload, reduction order and precision remain unchanged. This is distinct from
the older BK128/two-buffer trial and from R228's changed output tile.

The fixture links the exact selected native object: both native functions and
resource records remain unchanged, while one private template instantiation is
added. Actual graph inspection finds two distinct 256-thread functions, each
with grid 5×64. There is no helper kernel or production selector. Full ISA and
resource binding checks pass.

Every sample is in the [CSV](HC-DOWN-STAGE128.csv). Fourteen alternating paired
rounds include exactly two predeclared warmups; each arm uses the same graph
route, three independent operand banks and 16 replays, giving 48 complete calls.
No slow samples are dropped. Transfers, allocation, CPU checks and archiving
are outside both event windows. These are synthetic operator milliseconds,
**not model tokens/s**.

Numerical qualification passes 120 full F32/F16 array pairs, 216 FP64 witnesses,
36 one-bit negative controls, 18 invalid bindings, three changed-input graph
replays and 168 timed complete-array checks. Maximum FP64 witness absolute error
is 7.97153193837e-05. Asymmetric random, ±1, zero and subnormal inputs,
guards, immutable operands and rows 96/97/127/128/1023/1024/2047/2048/2049 are
covered. The separate CPU proof extends index/tail checks to 8192 rows; no GPU
numerical claim at 8192 follows. Matching unwritten buffers are rejected.

Frozen review and independent full saved-array CPU replay agree; all 20 artifact
hashes and external verification pass. Full raw arrays remain hashed remotely,
not collected locally. Peak CPU/GPU temperatures are 80.875/55.000 C.
No original-model inference, task-quality claim, MTP, precision change, remote
build/install/tuning, eviction or foreign cleanup occurred.

Plan `d90142ebb82dc3d2e6b7baaee1c49a7c263a736b3032d0a35318cf2106885dc6`; strong closure
`d88fde664808054bcf2d2e50d3a6477ffa0f2a62d9b4460ac2fcd0de1e34ac27`; release `ffe682c7e481f6e844f744740563d71ab8d7798f11eed7016fd034be684e481e`. Two external scans find
owned PID/start/groups absent, KFD empty, unchanged model metadata and exact
registry release tail. No ports were requested or qualified. Standing GLM-off /
original-five-FD waivers entail no held/released-lock claim. No owned job,
waiter, reservation or future grant remains.

The included source retains the ggml/GSQHalo MIT notice and pin
`5fc881b114c1ea130f5df6a30a98be2f8d397de6`, plus the existing SiLU helper's
provenance. [Complete validation](../../../../../development/validation/qwen-hc-down-stage128-2026-10-22.json).

This closes one P05 experiment. All 16 original proposal families and the
2300 PP / 37 ordinary-AR goals remain open; MTP optimization remains paused.
