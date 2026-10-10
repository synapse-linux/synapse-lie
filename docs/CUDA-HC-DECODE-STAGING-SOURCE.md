<!-- SPDX-License-Identifier: MIT -->
# HC decode operands, parameters and launch axes

The subsequent [paired raw-input increment](CUDA-HC-DECODE-PAIRED-SOURCE.md)
replaces the selected three-group ring with two outer GPI2 pairs. Raw down
H/SCALE/words and up ACT/words are prefetched; normalization happens on actual
group consumption, with retained operand registers before slot reuse. Installed
scheduled-IR and generated-code acceptance remain open.

Following `d921ce85`, this increment continues the selected original affine4
text decode at TensorFold v0.6.1 pin
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`. D2560/S4/LOW320,
rows1..16, down outputs320/324, SK32 and GPI2 remain. Build, preparation,
HOST/sanitizer/SDK/GPU/model/remote execution and all tests stay postponed.
Source was manually read; this is not compiler or model qualification.

## Complete dot producers and N-first warp ownership

Original `qmm._deq` produces all32 BF16 integers for a raw four-word column
before `tl.dot`. The private native `qmm_tiled_operand::dot_group` now loads
all four words with one aligned shared vector, produces every B-register pair
for both k16 steps, then produces both A-register tiles before either ordered
MMA consumer. Down has two n8 repetitions; up/mix has one. Each output retains
the original increasing K instruction order and its per-group affine FMAs.

The independently retained Triton compiler reference
`f797708c0626e5f9840ca5b0a98790e2c7cb09ad` selects MMAv2 on SM121.
`AccelerateMatmul.cpp::warpsPerTileV2` gives M1/N4 for both16x64 and16x32;
its chained-dot branch also gives M1/N4 for these shapes. The NVIDIA MMAv2
linear layout first covers eight N columns per warp, then extends registers
after the four-warp band. Down now maps repetition j to
`warp*8+j*32`, replacing the preceding native `warp*16+j*8` grouping. Raw B
columns, post-dot parameters and final output writers use that same ownership.
The up/mix j0 mapping stays `warp*8`. Lane/register ownership within the
m16n8k16 instruction is unchanged. MMAv2 source loops K, M, N; the native
two-step/two-repetition traversal retains that order.

This is correspondence to a retained upstream compiler reference. It does
not establish that the installed `3.7.1+gitf797708c.nv26.7` wheel has no
additional transforms or that its actual HC specialization uses these layouts.

## Post-dot parameters and up/mix group sums

Original HC loads scales/biases after the dot; up/mix loads XS afterward too.
The compiler reference's `AssignLatencies.cpp` normally selects loads feeding
dot operands. Other loads require an explicit loop stage attribute. Plain
`range` and `tl.static_range` in these original bodies have no such explicit
source annotation. The kernel's `num_stages=3` alone does not prove that
post-dot loads should be copied asynchronously. Actual scheduled IR remains
the authority for compiler-specific placement.

Selected native down/up now read their unpadded BF16 parameters directly into
registers after dot production. Complete parameter producers precede affine
FMAs. Each adjacent pair uses a four-byte load, including N324's648-byte
group stride and last four real columns. Since N320/324 and pair starts are
even, both members share the same mask; masked columns never form a global
source pointer. Padded raw word columns remain physically present.

Up/mix reads its two masked row sums directly from the original `[M,KG]`
global XS array at the current group. Padded rows supply zero. Selected stages
omit parameter scratch, and up/mix also omits its staged XS scratch. Down
keeps internally computed normalized XS shared with its dot/FMA consumers.
The declared native down arena, including inverse scratch, changes7168 to6400
bytes; the up arena changes5184 to4608. These are source declarations, not
compiled footprint, occupancy, spill or performance evidence. Original
fragment dispatch retains its existing arena and parameter representation.

## Original launch coordinates and remaining work

Selected down uses original `(1,ceil(N/64),32)` and pid_n on Y. Selected
up/mix uses original `(1,80,1)` and the dimension-block index on Y. Original
M is at most16, so the row grid is one. Linear block ordering, block counts,
128 threads/four warps per CTA and borrowed-stream launch ownership stay.
Other native shapes retain their separate grids.

The existing native asynchronous ring still advances per quantization group;
the original outer loop advances GPI2 groups. `LowerLoops.cpp` derives cyclic
buffers from scheduled def/use distance, not the requested stage count alone.
Exact outer-iteration prefetch, buffer counts, commit/wait placement and the
installed implicit shared/register conversions remain completion work. No
inference that three native group buffers equal original stage3 is accepted.
Current instruction/math, generated resources/hazards, whole State/logit/token
parity and matched repeated long-context PP/TG remain deferred as well.

Public ABI and C17 reactive State/resources/credits/workers are unchanged from
`d921ce85`; no allocation, event, HOST wait, worker or publication owner is
added. Existing spans and guards remain borrowed through completion/drain.
Jinja and prompt encoding remain separate client work.

[Source identities](../third_party/tensorfold-hc-decode-staging-source-audit.json).
[Compiler reference](../third_party/triton-f797708c-pipeline/README.md).
[Preceding tiled selection](CUDA-HC-DECODE-TILED-SOURCE.md).
[Inference checklist](ALGORITHM-PARITY.md#remaining-inference-source-work-before-the-grouped-test-campaign).
