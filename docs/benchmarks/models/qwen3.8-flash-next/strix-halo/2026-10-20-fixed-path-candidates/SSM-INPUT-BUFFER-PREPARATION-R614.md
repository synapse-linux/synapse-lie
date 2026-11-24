<!-- SPDX-License-Identifier: MIT -->
# SSM input-address preparation R614: CPU/static only

No R614 GPU run or throughput result exists yet. This private candidate changes
only address delivery of the original F16 activation vectors: native flat64bit
pointers become typed buffer resources with32bit offsets. Selected original-Q8
weight delivery stays buffer-mode2. BM256/BN128/BK2, eight wave32 groups,
prefetch, LDS, ordered WMMA/F32 arithmetic, convolution, history and tails stay.
No precision conversion, new global memory, repacking or default is introduced.
R584 remains selected; MTP stays paused.

The canonical `f16_projection_body.inc` is unchanged. A fail-closed build-time
composer makes two bounded edits into a private generated include. Reversing
the edits recovers the exact canonical bytes; three missing/ambiguous/changed
anchor controls refuse. CPU and GPU code share the actual coordinate helpers,
which are checked independently against original64bit reference coordinates.
There is no second maintained numerical body. The original25 GPU functions
and their complete metadata remain exact in the26-function module.

Five focused CTests pass, including normal and ASan/UBSan/LSan entry and layout
checks. Per mode:128 valid entry bindings,6400 pre-enqueue refusals,256 sticky
failure checks;6062080 vector coordinates,5918720 live vectors with exact
single ownership,143360 masked tail vectors and440 invalid-coordinate refusals.
Twelve arguments/160byte ABI and the unchanged convolution boundary entry are
checked. Four actual wrong-HIP instantiations fail their intended guards.
Local GPU visibility is masked; CPU peak80.750 C is below98 C.

| Full function/resource fact | Parent | Candidate |
|---|---:|---:|
| Metadata used VGPR | 211 | 210 |
| Descriptor reserved VGPR | 248 | 248 |
| SGPR | 23 | 26 |
| LDS bytes | 49152 | 49152 |
| Scratch bytes | 0 | 0 |
| Static instruction packets | 3868 | 3865 |
| Buffer128bit load sites | 8 | 16 |
| Global128bit load sites | 136 | 128 |
| WMMA instructions | 64 | 64 |
| CTA barriers | 2 | 2 |

These are complete-object ISA facts, not GPU speed or measured occupancy.
Activation instruction payload remains671088640 bytes per2048-token chunk;
Q8 weight instruction payload remains713031680 bytes. Neither is a measured
DRAM count. F16 input values are already present in the selected baseline;
this candidate does not convert F32 input to F16.

Final numerical object SHA256:
`d82f1e3f9a64d899daf4ecf5f9bc5e3585b7eddaf1fbbeb1c5020832dee10606`.
Final complete image SHA256:
`0e754a5c28f8cc0af860032b0d55433a76d4ea8f34cc88fdad6a5a18fef93c5a`.
Initial build/audit evidence remains separately retained; final gates bind the
shared-helper rebuild and its fresh complete-image audit.

GPU input-refresh/coherence, full arrays, FP64 witnesses, history/tails, changed
input/coefficient graph replays, actual loaded module and complete-operator
timing remain required. They have not passed by compiling this code. R612 is
still the sole admitted GPU scope; its frozen sources remain exact. Finish and
release it before any new GPU qualification. No R614 model caller is connected.

[Hash-bound preparation receipt](../../../../../development/validation/qwen-ssm-input-buffer-preparation-2026-10-30.json).
[Latest actual experiments and test gaps](LATEST-EXPERIMENT-TESTS.md).
