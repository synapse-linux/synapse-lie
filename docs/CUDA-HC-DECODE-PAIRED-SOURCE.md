<!-- SPDX-License-Identifier: MIT -->
# HC paired raw-input prefetch

## Direct injected HC-down boundary — 2026-10-10

The same direct HC-down comparator now accepts the pinned N=324
hyper-connection-with-inject shape. Python/Triton selects separate SM121
cubins for rows 1 and 5; those exact binaries use SK32, GPI2 and 12,800
bytes of dynamic shared memory. The selected native
`lie_hc_tiled::down<false,true>` and original kernel match every NORMED BF16
and F32 partial bit in bias-only, dot-only and combined synthetic arms at
both row counts, with three stable original repetitions per arm. This
qualifies the injected numerical operator boundary, not model State/logits,
other shapes, generated register payload or throughput.
[Exact receipt](../benchmarks/2026-10-10/hc-direct-inject-exact.json).

## Direct original/native HC up/mix boundary — 2026-10-10

Pinned Python/Triton selected separate N=10240/K=320, four-stream GPI2
SM121 up/mix cubins for rows 1 and 5. A direct CUDA comparator launches those
exact cubins and the selected `lie_hc_tiled::upmix<false,false>` on the same
synthetic ACT, ACT_SUMS, tiled affine4 words, BF16 scale/bias and NORMED
buffers. Every MIXED BF16 element and every mixed group-sum F32 element
matches bit for bit at both row counts. Three original repetitions per count
are stable, and a separate Python/Triton launch confirms the selected cubin
hashes and stable outputs. This is a numerical boundary for that specialization,
not whole-model or throughput qualification. The separate injected down
boundary is documented above; other shapes and model State/logits remain
open. [Exact receipt](../benchmarks/2026-10-10/hc-direct-upmix-exact.json).

## Direct original/native HC-down boundary — 2026-10-10

The pinned Python/Triton runtime compiled separate N=320, SK32, GPI2,
no-inject SM121 cubins for `M=1` and `M=5`. The earlier direct C test had
used a retained NX37 cubin selected in a different `M` situation; it produced
intermittent zero partials when passed those row counts. The first test had
also mixed native N=324/inject with original N=320/no-inject. Both failed
setups and their exact exits remain in the
[earlier boundary receipt](../benchmarks/2026-10-10/hc-direct-down-boundary.json).
The original PTX 9.3 itself could not load on the `.158` driver, so the
comparison uses the pinned Python-selected cubins and their recorded
12,800-byte dynamic shared-memory requirement.

The corrected direct comparator launches `down<false,false>` and the matching
row-specific original cubin on identical synthetic H, PSS, norm scale,
affine4 words, BF16 scales and biases. The one-row and five-row bias-only,
dot-only and combined arms match every NORMED BF16 and F32 partial bit. All
18 original launches are stable and produce zero unexpected zero partials;
the separate Python/Triton launcher also repeats each row case three times
with stable results. This qualifies that specific HC-down numerical boundary.
The separate up/mix and injected down boundaries are documented above. Other
row shapes, original-weight State/logits and performance remain open; the HC
decode parent item is not yet closed.
[Exact receipt](../benchmarks/2026-10-10/hc-direct-down-exact.json).

## Selected B transport source increment — 2026-10-10

The selected tiled down and up/mix kernels now publish every dequantized
8-column by 32-input B tile in warp-private shared memory and reload its four
8-by-8 matrices with `ldmatrix.x4` before their ordered BF16 MMAs. This closes
the *source transport difference* identified in the prior section below:
native code previously fed the exact 0..15 BF16 B values directly from
registers. The raw four-word producer, group order, two-pair async ring,
post-dot scale/bias accumulation and public C17 loans remain unchanged. The
shared tile is reused only after its four register fragments have been loaded;
one warp synchronization orders each tile's stores and loads.

The source-bound coordinate verifier now checks one producer and one
`ldmatrix` register consumer for all 20,480 selected down and 40,960 up/mix
B values across ten groups, in addition to the existing A/C and async checks.
The new SM121 build exits 0. Read-only disassembly shows the selected
unguarded down `LDSM` count rising from 4 to 8 and up/mix from 80 to 120,
while their static HMMA and async-copy counts remain 8/80 and 18/112. One
supervised original-weight C1 8K/256 run also matches all 256 physical output
IDs against TensorFold's reference prefix. These are a symbolic coordinate
proof, a static transport witness and one end-to-end output witness.
Dynamic register contents, intermediate State/logits, other row counts,
shared-memory footprint and matched performance still require qualification;
the HC decode acceptance checkbox remains open. The discussion of native
direct-register transport below describes the *preceding* implementation.
[Build, disassembly and smoke receipt](../benchmarks/2026-10-10/hc-bshared-source-smoke.json).

An isolated SM121 build tested the pinned PTX's packed `fma.rn.f32x2`
accumulation for adjacent down/upmix output columns. The trial emitted 384
static packed PTX FMAs where the prior native object emitted none, but ptxas
lowered them to the same scalar FFMA count. In selected unguarded up/mix SASS,
FFMA stayed at 320 while total static instructions rose from 4000 to 4096,
including more register moves and logic. No model or performance run was made.
The variant was rejected and the selected source restored byte-for-byte;
the experimental capsule/build were removed after evidence collection. This
does not close the HC generated-payload or performance gate, and the active
roadmap remains **40 checked, 21 open**.
[Static comparison receipt](../benchmarks/2026-10-10/hc-f32x2-static-rejection.json).

## Current selected source — 2026-10-09

The selected shared HC path now commits each async input class separately,
in the original order: down H, SCALE, words (three commits per group) and
up/mix words, ACT (two commits per group). The retained original PTX has
12 down commits before `wait_group 6` and eight up/mix commits before
`wait_group 4` for the four-group prologue. Native `wait_pair<3>` and
`wait_pair<2>` now use those same constant allowances for all five pairs,
including the masked tail; the final drain uses `wait_group 0`. Each outer pair refills its
two retired slots after both ordered dot/scale/bias consumers, matching
the original TTGIR loop position. Down H/words use 8-byte lane copies,
SCALE 4-byte copies; up/mix words/ACT use 4/8-byte lane copies. The lane
coordinates follow the original blocked layouts, and an exhaustive HOST
enumeration confirms that the up/mix ACT shared-byte mapping is unchanged
for all 1024 bytes. The hash-pinned
[current MMA-coordinate receipt](benchmarks/2026-10-09/hc-tiled-mma-coordinates-47728279.json)
also passes after the lane change, with the previous 20,480/40,960 A/B
coordinate and 1,024/2,048 output counts intact. The retained down/up PTX SHA-256 values are
`349a9264d1286261206413328af19895a2b8116745f7e05691522a2f3df7bb9c`
and `ade1d473c0fa3fa4c487ede9f12eacb3a1af1d5e27b8cfc8756c3aebcc4e920b`.
No mathematical operation, result layout,
C17 reactive owner or public ABI changes. The later
[dedicated `.158` build](benchmarks/2026-10-09/mlx-hc-tail-build-a7a3a844-r1.json)
compiled and linked this source with the GPU hidden. It has not run the model.
Installed generated scheduling, numerical values and speed remain separate
acceptance questions.

A subsequent [read-only PTX/SASS inspection](benchmarks/2026-10-09/mlx-generated-hc-rope-a7a3a844-r1.json)
of the newly compiled selected object confirms the down kernel's 18 static
commits, `wait_group 6/0`, 12 eight-byte and six four-byte async copies, and
eight BF16 MMAs. Up/mix retains 112 static commits and 80 BF16 MMAs. Its
static SASS has 40 four-byte word copies versus 56 in the original, while
both have 56 eight-byte copies; native also has fewer `LDSM` and CTA
barriers. The raw SASS counts include branch bodies and cannot prove which
instructions execute. A separate dynamic-path/register-payload comparison
is still required before accepting generated transport or numerical parity.

Checkpoint `47728279` closes that concrete copy-class gap: the selected
up/mix word producer now issues `cp.async` with source size zero into the
admitted shared slot for masked positions 10–13. Its source pointer stays at
the admitted weight base, so no out-of-loan address is formed. The first
attempt also changed down SCALE/word masked copies, but produced two fewer
static down eight-byte copies; that down edit was reverted. The final
[build/SASS receipt](benchmarks/2026-10-09/mlx-hc-upmix-zero-fill-47728279-r1.json)
shows original/current 56 four-byte and 56 eight-byte up/mix copies,
including 16 `!PT` zero-fill copies of each width, with 112 commits and 80
BF16 MMAs. Down retains its original 6/12 copy split, 18 commits and eight
MMAs. Native still has fewer `LDSM` and CTA barriers due different
shared/register transport; this correction does not certify dynamic values
or throughput.

The selected original PTX makes one transport difference concrete. In down,
the first dequantized B tile is converted with `cvt.rn.bf16.u32`, written with
`st.shared.b16`, then read with `ldmatrix` before the four ordered MMAs
(`_qmm_hcdown.ptx`, lines 698–786). Up/mix uses the same convert/store/load
sequence before its two MMAs (`_qmm_upmix.ptx`, lines 295–341). Native
`qmm_tiled_operand::pairs` extracts the same 4-bit integers and forms B
registers with `sub.rn.bf16x2` of `128 + q` and `128`, then feeds those
registers directly to the same BF16 MMA operands. Every q in 0..15 and the
subtraction result are exactly representable in BF16. Native still loads A
through `ldmatrix`; it does not need the original's B shared publication and
reload barrier. This accounts for an identifiable class of the extra original
matrix loads/barriers; the static count difference is not an omitted dot or
precision conversion. The original PTX hashes are recorded above; inspected
native PTX SHA-256 is
`7e25cfd1c64263d3940f674e8e27ca50327be8ec6317acff448a59529ca9d074`.
This is a source/PTX operand-path classification, not proof of emitted runtime
register contents, async safety or numerical parity.

The earlier [pair-wait correction](benchmarks/2026-10-09/hc-pair-wait-source.json)
moves the native async wait to the beginning of each GPI2 outer iteration.
The original selected down/up TTGIR also waits once for both groups in a pair.
At that checkpoint native committed once per group, so its wait allowance was
two newer groups for the first four pairs and zero for the last pair. The
current input-class commit correction above supersedes that source policy;
the earlier binary and resource figures below predate both corrections.

The later [up/mix source correction](benchmarks/2026-10-09/hc-upmix-unroll-source.json)
requests all five outer GPI2 pairs expanded per stream. Retained original
SM121 C1 cubin has 80 static HMMAs; the preceding native shared kernel had
16 in a five-trip loop. The later
[build receipt](benchmarks/2026-10-09/hc-upmix-unroll-build.json) confirms
80 static HMMAs in native SASS. This changes the selected generated scheduling
shape without changing group order or arithmetic; exact values and speed
remain unverified.

The later one-row dispatch correction also selects this paired asynchronous
shared-memory body for rows=1 down and up/mix. Its former register-transport
specialization remains in source but is no longer called by the tiled launch
wrappers. Retained current-pin SM121 TTGIR confirms four raw shared slots and
five outer pairs in the original C1 case. This later edit compiled and linked
under the dedicated `.158` lease but has not run the model. The new binary
lists only shared HC instantiations; source and build evidence are in the
[source receipt](benchmarks/2026-10-09/hc-selected-async-source.json) and
[build receipt](benchmarks/2026-10-09/hc-async-build.json).

Following `6a21b77d`, selected original affine4 text decode now uses the
paired raw-input HC executor in `kernels/cuda/hc_tiled.cuh`. Actual existing
guarded and unguarded C17 norm/down and up/mix launch wrappers select it for
tiled weights. There is no new client or HTTP-specific inference route.
This initial source increment was uncompiled at its own checkpoint. Later
builds culminated in the linked `da3d64ee` correction above; model execution,
numerical qualification and performance tests remain postponed.

## Original source and direct-load policy

TensorFold v0.6.1 pin `17c73e189f5e6a5304cda7ea37f086f9c49b4788`,
`qwen4_exp/cuda/qmm.py::_qmm_hcdown/_qmm_upmix`, has five outer iterations,
each with two statically unrolled group32 operations. Both request stage3.
The retained official Triton reference at
`f797708c0626e5f9840ca5b0a98790e2c7cb09ad` assigns direct eligible dot loads
`num_stages-1` latency. Ordinary MMAv2 `LowerLoops.cpp` allocates cyclic
storage from actual def/use stage distance; its extra WGMMA buffer does not
apply. With direct distance2 and GPI2, each unrolled producer has two buffers:
two outer iterations contain four distinct groups.

Private reusable MIT `qmm_tiled_pipeline::DirectDotRing<3,2>` spells this
reference policy. Slot is `((group/2)%2)*2+group%2`. The prologue loads groups
0..3. After both members of the current outer pair have completed their
ordered consumers, their slots are refilled with g+4 when g+4<10. The original
arithmetic loop still visits increasing
groups0..9 as five ordered pairs. Slots retire with CTA barriers before reuse.

This is a source translation of the reference direct-load case. Actual
installed scheduled IR can exclude a load, choose a different first-use
distance or apply additional transforms. The installed NVIDIA wheel and its
generated specialization remain authoritative for those acceptance decisions.

## Raw down operands and consumption

The preceding native ring synchronously read H/SCALE and normalized future
groups before their consumption. The new selected down copies raw masked
BF16 H, raw F32 SCALE and raw tiled words into its four group slots. Masked H
uses an admitted base pointer with zero filling; no padded-row pointer outside
the physical loan is formed. H and word offsets meet their original alignment.
The C17 SCALE contract admits four-byte alignment. Every selected SCALE
producer now uses one `cp.async` 4-byte copy per lane of warp zero, matching
the original PTX without an alignment-dependent copy-width branch. Down
words use one 8-byte copy per lane. No floating conversion or new input
rejection is introduced.

On current-group consumption, complete H/SCALE register producers precede the
original two rounded F32 multiplications and final BF16 cast. The same retained
BF16 tensor supplies the masked pid_n0 NORMED store, swizzled MMA scratch and
group32 sum. Complete raw/B/A operand registers and two row sums are retained
before the raw slot retires and future copies start. Ordered MMAs and post-dot
unpadded scale/bias FMAs then consume only those register loans.

The down raw slot is1024 H +128 SCALE +1024 word bytes. Four slots plus1024
normalized BF16,64 group-sum and64 inverse bytes declare9856 bytes in total.
This is a source declaration sum, not a compiled allocation or occupancy.
N320/324 masks, N-first down repetition, SK32 partial writers and internal-only
XS/no global NORM_SUMS remain as in the preceding source increment.

## Up/mix and tail completion

Each ordered stream starts its own four-slot raw word/ACT prefetch. Complete
B/A registers retire a slot before future g+4 copies can overwrite it. Dot,
direct post-dot parameters/XS, BF16 UP rounding, sigmoid/product and ascending
stream accumulation retain the original per-output order. UP stays internal.
The 32x4 raw-word tile uses one 4-byte copy per lane; the 16x32 ACT tile uses
four BF16 values in one 8-byte copy per lane. Both preserve the existing
complete shared tile after the lane remap.
Four1024 ACT +512 word slots declare6144 bytes. After full stream retirement,
the first raw slot is reused for the unchanged rounded BF16 mix/group conversion.

The two future positions are submitted after every outer pair, including
masked groups 10–13 after the valid groups 0–9. For those positions down H
and up/mix ACT issue zero-fill `cp.async` to an admitted shared slot with a
valid base pointer; down SCALE/words and up/mix words skip their global copy
but still commit an empty group. This follows the retained TTGIR masks
(`i < 3`) and constant original PTX waits of six/four newer commits. The
[NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
defines an empty `cp.async.commit_group` as a valid, trivially complete
group. No masked position forms a source pointer past the admitted model
loan. Each member retains its CTA publication and slot-retirement barriers;
a final `wait_group 0` and CTA barrier drain each stream and the down kernel.

The current native source no longer coalesces the original input classes,
refills before the pair finishes or omits masked tail groups. Identity of
final commits, barriers, async copy widths, swizzles,
shared/register conversions and generated instruction order is not accepted
from this source policy alone.

## Selected MMA coordinate proof

The hash-pinned [source/ISA reproducer](../tools/verify_hc_tiled_mma_coordinates.py)
checks the selected down and up/mix four-slot tiled source against TensorFold
`qmm.py::_deq`, its ordered group loops and NVIDIA's `ldmatrix.x4` /
`mma.m16n8k16` BF16 fragment layout. Every raw/normalized A shared tile has
512 unique BF16 cells. Across ten groups and four warps, all 20,480 down A
operand coordinates and all 20,480 down B coordinates agree; up/mix has 20,480
A coordinates per stream geometry and 40,960 B coordinates across four streams.
The C fragment publication covers exactly 1,024 down and 2,048 up/mix output
coordinates without duplicates. The [initial receipt](benchmarks/2026-10-09/hc-tiled-mma-coordinates.json)
and [current source-bound rerun](benchmarks/2026-10-09/hc-tiled-mma-coordinates-47728279.json)
agree on these numerical counts.

This closes the *logical source/fragment coordinate selection* for the selected
tile. It does not execute either GPU program or establish the emitted register
bits, BF16/FP32 arithmetic, asynchronous schedule, faults or throughput. The
earlier commit, refill and masked-tail differences are corrected in current
source; installed scheduling and numerical qualification remain open.

## Ownership and remaining acceptance

D2560/S4/LOW320, rows1..16, GPI2, original grids,128 threads/four warps per
CTA, borrowed streams/guards and public C17 ABI are unchanged. Fragment
dispatch remains separately instantiated with its existing contract; a static
guard rejects using that old body for tiled dispatch. No allocation, SDK event,
HOST wait, worker, reactive credit or persisted State/KV owner is added.

Current installed compiler specialization, math/reduction/FTZ behavior,
registers/spills/hazards/footprint, whole State/logit/token parity and matched
repeated cold/warm long-context PP/TG still need the deferred grouped campaign.
Complete selected-path source/launch review remains open elsewhere in the
engine. This conversion establishes no measured speedup or complete parity.
Jinja/frontend and the separate MTP/vision forks do not close those gates.

[Source identities](../third_party/tensorfold-hc-decode-paired-source-audit.json).
[Compiler reference](../third_party/triton-f797708c-pipeline/README.md).
[Preceding HC operands/parameters](CUDA-HC-DECODE-STAGING-SOURCE.md).
[Inference checklist](ALGORITHM-PARITY.md#remaining-inference-source-work-before-the-grouped-test-campaign).
