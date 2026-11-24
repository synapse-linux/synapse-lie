<!-- SPDX-License-Identifier: MIT -->
# HC-down balanced tile: exact outputs, slower operator

The private 32-feature/64-token tile is **not admitted**. It preserves the
original F16 operands, ordered F32 accumulation chains, scale/SiLU and F32/F16
publication, but increases complete-operator latency by **9.576%**. The selected
normal R223 product remains unchanged.

| Complete operator, 2048 tokens | Native 64 features × 32 tokens | Candidate 32 × 64 |
|---|---:|---:|
| Mean ms/call | 0.760351049 | 0.833164599 |
| Observed ms/call range | 0.743077517–0.786508162 | 0.813562473–0.844748417 |
| VGPR / SGPR | 138 / 26 | 139 / 26 |
| Static LDS bytes | 50,688 | 50,688 |
| Reported VGPR/SGPR spills / private scratch | 0 / 0 / 0 | 0 / 0 / 0 |

None of the 12 measured pairs improves. The same graph route uses three
independent operand banks, 16 replays and 48 complete calls per arm. Exactly two
of 14 alternating rounds are predeclared warmups. Every sample remains in the
[CSV](HC-DOWN-BALANCED-TILE.csv). Allocation, transfer, CPU checks and archiving
are outside both event windows. These are synthetic operator milliseconds,
**not model tokens/s**.

Both tiles use 256 threads, eight wave32 groups, BK256, one LDS buffer,
40 stages, 81 dynamic barriers and 2048 outputs per CTA. The captured graph
binds native grid 5×64 and candidate 10×32 to two distinct functions, without
helper kernels. The native object comes directly from selected R223: its two
functions and resource records remain exact in the fixture. The candidate adds
one template instantiation. The ISA/resource audit passes; achieved occupancy,
physical bandwidth and a causal explanation of the regression are not measured.

Numerical qualification passes 120 full F32/F16 array pairs, 216 FP64 witnesses,
36 one-bit negative controls, 18 invalid bindings, three changed-input graph
replays and 168 timed complete-array checks. Maximum FP64 witness absolute error
is 7.97153193837e-05. Asymmetric random operands, ±1, zero, subnormal,
rows 96/97/127/128/1023/1024/2047/2048/2049, guards and immutable inputs are
covered. A separate CPU index proof covers 8192 rows; it is not GPU numerical
qualification at that shape. The reviewer also rejects matching unwritten F32
buffers.

Frozen review and independent full saved-array CPU replay agree. All 20 artifact
hashes and external closure pass. Raw arrays remain hash-verified remotely;
they are not claimed collected locally. Observed peak CPU/GPU temperatures are
87.125/56 C. No original-model inference, task-quality assessment, MTP, new
precision conversion, remote build/install/tuning or foreign cleanup occurred.

Plan `bb32a578644b240161854f89207af00d5ae788e4a3779bb78ce2d00f07ed765c`. Strong closure
`a63978ef92f39901ba021e909166cfe8b5ec3588758e0032d30c3e0b598ace24`; release `3ccacdfaa0412d9b8fa0056680560f62ed56c8479663c0919b326a4828546922`. Two external scans find
owned PID/start/groups absent, KFD empty, unchanged model metadata and exact
registry release tail. No server ports were requested or qualified. Standing
original-five-FD/GLM-off waivers entail no lock-acquisition/release claim.
No owned job, waiter, reservation or future grant remains.

The included parent source retains the ggml/GSQHalo MIT notice and pin
`5fc881b114c1ea130f5df6a30a98be2f8d397de6`, plus the existing scalar SiLU helper's
provenance. [Full validation](../../../../../development/validation/qwen-hc-down-balanced-tile-2026-10-22.json).

This closes one P05 experiment. All 16 proposal families and the 2300 PP /
37 ordinary-AR targets remain open. This tile change is distinct from the
previous BK128/two-buffer pipeline experiment.
