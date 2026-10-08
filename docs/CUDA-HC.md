<!-- SPDX-License-Identifier: MIT -->
# CUDA hyper-connections

The [current decode-producer increment](CUDA-HC-DECODE-PRODUCERS-SOURCE.md)
restores complete normalized/UP/NORMED producers, selected GPI2 loops, zero
padded XS and raw BF16 group conversion. C17 owners stay; current generated
and whole-model acceptance remains deferred along with all builds/tests.

The [current producer-phase increment](CUDA-HC-PHASES-SOURCE.md) restores
whole-tensor fused write/norm phases and retains rounded BF16 values through
HC output and reduction consumers. Original archived compiler text guides
source conversion; current generated/numerical acceptance remains deferred.

The [current fused HC source](CUDA-HC-FUSED-SOURCE.md) restores complete
prefill MMA→BF16→blocked gate/mix conversion and vector group sums, fused
write/norm producers and selected decode down/up constants. It is uncompiled/
unrun. Historical qualification below applies to its earlier source only;
startup byte gates and fallback are preserved. Builds/tests remain postponed.

The [current complete-producer increment](CUDA-HC-RMS-PRODUCERS-SOURCE.md)
adds four-channel separate writeback/norm/selected-act/mix input/output vectors.
Ordered per-channel math, source shared arrays, launch grids, guards and C17
reactive owners stay. It is uncompiled/unrun; builds and tests remain postponed.
Earlier sections retain their own checkpoint scope.

The [current writeback source conversion](CUDA-EMBEDDING-HC-SOURCE.md) adds
selected mode/D2560/S4/slots11/partial constants to separate and fused residual
paths while preserving their numerical stages. It is uncompiled/unrun; all
builds/tests remain postponed. Earlier sections below retain their checkpoint
scope, including their statement that writeback was unchanged at that time.

## Separate-kernel source conversion — 2026-10-08

Current separate normalization, activation and mix restore the frozen v0.6.1
`qwen4_exp/cuda/glue.py` launch geometry. These changes are uncompiled and
untested; the owner postponed all builds/tests until functional conversion is
complete. Historical results below retain their exact earlier source scope.

| Separate operator | Previous native mapping | Current source mapping |
| --- | --- | --- |
| Normalization | 256 values, 256 GPU threads, wide/256 blocks per row | 512 values, 128 GPU threads, wide/512 blocks per row |
| Selected activation | 128 GPU threads iterate 128-value waves | LOWP512, 128 GPU threads own four adjacent values each; mask at LOW320 |
| Mix | 256 values, 256 GPU threads; runtime stream loop | 256 values, 64 GPU threads; compile-time ordered stream loop |

For the selected D2560/S4/LOW320 model, normalization uses twenty blocks per
row and mix ten. Normalization retains constant D/S; activation specializes
prefill versus ordered SK32 decode and injection presence. Decode adds slices
1..31 after slice0, rounds once to BF16, then performs the original separate
division/BF16/SiLU stages. Other low ranks and slice counts retain the existing
activation fallback. Mix specializes the admitted stream counts1/2/4/8. The
checked HC contract admits D divisible by512; the unused 256-value normalization
fallback is removed without widening or narrowing that contract.

Each vector lane accumulates four adjacent BF16-rounded values before an
eight-lane 4/2/1 butterfly. One lane per eight stores its disjoint group32 sum.
Inactive activation padding contributes zero; all launched warp lanes reach
the collective. The uniform upstream fault guard precedes numerical accesses.
Normalization retains the existing shared inverse/barrier and inverse-RMS
helper. Source launch/rounding correspondence does not establish generated
Triton/CUDA instruction or transcendental identity; those gates remain deferred.

Fused norm/down and up/mix, writeback, projection slice policy, public ABI,
borrowed span lifetimes and C17 reactive scheduling are unchanged. This is a
shared numerical operator used by model clients, separate from HTTP; fewer GPU
threads within one block do not change HOST worker counts or prove speedup.
The current derivation retains original Apache/MIT notices in
`third_party/tensorfold-hc-vector-source-audit.json`; the frozen vendor and
historical qualification receipts are unchanged.

The optional `lie_cuda_hc` library composes hyper-connection readout from C17:
per-stream RMS normalization → down projection → SiLU/injection → up projection
→ stream mixing. A separate writeback accepts a BF16 branch, ordered MoE slots,
ordered F32 partials, or no branch. These operators are used by the complete
48-layer Qwen text graph. Its C17 weight binding verifies original attention/MLP HC and final
mixer operators. The [linear-layer composition](CUDA-LINEAR-LAYER.md) now
connects these operators to projected GDN and MoE with guarded writeback.

## Ownership and shapes

`include/lie/cuda_hc.h` declares ABI 1 with explicit borrowed spans and an opaque,
non-default stream. Shape/layout validation is available without CUDA. Rows are
1..65535, dimensions are multiples of 512 up to 65536, streams are 1/2/4/8 and
low rank is a multiple of 32 up to 4096. Epsilon must be finite and positive.
Readout spans are pairwise disjoint. Writeback permits only exact H/HOUT aliasing;
partial overlap, overlap with other operands and nonzero unused spans refuse
before launch. Required extents, alignment and address arithmetic are checked.

Submission allocates nothing, starts no thread, performs no host wait and makes
no state publication. Inputs, scratch, weights and outputs must survive stream
completion, including cancellation and partial submission failure. The owner
must check completion and numerical/fault state before exposing an output.
These functions do not yet implement shared executor ABI asynchronous completion.
Captured graphs also borrow their fixed pointers and shapes.

H is BF16 `[rows,streams,dims]`. Writeback computes F32 partial sums of squares
`[rows,dims/256,streams]` and can copy H to a distinct HOUT even with no branch.
Scale is caller-prepared F32 `[streams*dims]`; converting checkpoint scale-versus-
delta normalization conventions is handled by the loading API below. PSS,
mixed activations and projection scratch are dispatch data, not prefix state.

## Arithmetic

Writeback rounds the combined branch to BF16 and blends it with injection and
the residual through one BF16 FMA. Retained original Triton artifacts contract
the apparent intermediate source cast into this instruction. The preceding
native two-round expression differs on actual model inputs even with an exact
projection. MoE slot combination uses explicit F32 FMA in slot order;
partial-slice combination uses ordered F32 addition. The port compiles HC with
`--fmad=false` and retains these explicit FMA operations. Public HC ABI1,
borrowed spans, guards and completion ownership remain unchanged.
[Original-weight branch and full-forward checks](DGX-HC-BLEND.md) distinguish
the exact writeback from remaining whole-model differences.

PSS now matches the original adjacent-four order:64 CUDA threads each own four
adjacent values, square element1 then add squares0/2/3 with FP32 FMA, reduce
each32-lane warp and combine two warp totals. Block barriers protect reuse by
the next stream. Group32 sums likewise use adjacent-four accumulation and an
eight-lane reduction. The [preceding native-tree measurements](DGX-HC-WRITEBACK.md)
remain historical results; [original GPU exactness](DGX-HC-ORDER.md) qualifies
the subsequent arithmetic correction independently of throughput.

Normalization sums those chunks in order for each stream, applies RMS and the
scale, and stores BF16 plus32-element F32 group sums. The launcher prepares the
rounded F32 reciprocal of the checked dimension. Explicit FP32 FMA of total,
reciprocal and epsilon, then sqrt.approx/div.full, preserves the final original
cubin's contract. Its earlier PTX division/addition is fused during assembly;
copying only that pre-optimization expression leaves a BF16 midpoint mismatch.
Both standalone and fused down use this helper. Decode down uses explicit
F32 `[parts,rows,low+injection*streams]` partials. The additive qmm partial API
accepts powers of two up to 32 dividing K/32, validates the complete partial
extent and borrows precomputed input sums. It does not perform the final slice
reduction. The HC family shape policy selects **32 slices** for 324×10240 and
320×10240; the ordinary qmm entry points retain their existing policy.

Activation sums decode slices in order and rounds once to BF16. Prefill instead
consumes a BF16 down projection. Both round division by stream count before SiLU;
injection is twice the BF16 sigmoid of that divided value. Up projection consumes
the stored activation group sums in decode. Mixing rounds sigmoid and each gated
stream product to BF16, adds streams in order, divides by stream count, rounds to
BF16 and writes the mixed group sums.

Eligible decode rows≤16 now use **three kernel submissions**: fused
normalization/down, activation/injection, then fused up/mix. A down slice must
fit inside one stream and divide its dimensions; up projection must use one
split. Prefill, larger rows and other valid generic geometries retain five
submissions. Both paths preserve every borrowed intermediate, BF16 rounding,
ordered FP32 partial and group sum. Guards suppress reads/writes uniformly.
The [complete original-model fusion comparison](DGX-HC-FUSION.md) passes native
exactness but establishes no throughput gain; performance acceptance remains open.
An enqueue-only C interface and graph capture are useful integration primitives,
but do not establish a reactive speedup or target throughput.

The [equal-input RMS and complete-prefill gate](DGX-HC-NORM.md) qualifies this
FMA correction against both original GPU paths, including initial logits.
Full sampled decode remains a separate failed/open gate; no tolerance or
uncomputed-scratch comparison is used to accept it.

## Qualification design

`test-cuda-hc` runs only through explicit leased GPU admission. It uses synthetic
activations, scales and raw affine4 weights, including the model's 2560/4/320
geometry, a final mixer without injection, and smaller/wider stream variants.
The later original-weight campaign below reuses those GPU checks with checkpoint
weights and scales. Neither campaign performs a CPU model forward.

Independent GPU scalar oracles check writeback exactly and each nonlinear stage
conditionally on that stage's actual inputs. The nonlinear oracle uses double
exp/sqrt with a maximum one-BF16-step test tolerance; this is not a model-quality
threshold or a claim of bit equality with Triton. Separate GPU FP64 oracles sum
raw affine4 products for every decode partial, and BF16-dequantized products for
prefill. They check F32 values against the conservative qmm roundoff envelope;
BF16 projection outputs must exactly round the corresponding native F32 result.

PSS and group sums are compared with FP64 sums and `gamma(8)`/`gamma(5)` absolute-
magnitude envelopes, respectively, plus `2^-120`. Ordered BF16 operations,
uneven row chunks, in-place/out-of-place writeback, repeated CUDA Graph replay
and immutable inputs have separate exact checks. No numerical CPU fallback or
full model token generation is part of these tests.

Writeback also checks every FP32 PSS bit against an independent scalar GPU
tree, using the independent BF16 writeback output. The scalar tree uses no
warp collectives or block barriers. Finite mixed-exponent fixtures exercise
rounding that short dyadic fixtures can miss. `test-cuda-hc writeback ROWS
GEOMETRY` additionally admits 129/257/2048 rows for these six writeback modes;
the complete readout fixture admits 1/7/16/17/33 rows. It additionally checks all
intermediates against the decomposed path and exact clear-guard execution. Both
clear and blocked device guards preserve exact output, and a blocked guard
borrows an uninitialized H operand to check suppressed reads under initcheck.

## Synthetic native result — 2026-10-02

All **14 final cases** pass on GB10: model geometry at 1/7/17/33 rows and
mixer/small/wide geometries at seven rows, each in decode and prefill. Each case
also checks six writeback variants (none, BF16 branch, 33 BF16/F32 MoE slots,
one/32 F32 partials). Every conditional nonlinear comparison has observed zero
BF16-step difference for these fixtures, against a permitted maximum of one.
The maximum aggregate FP64 error/bound ratio is **0.294312**, below one. Uneven
chunks, in-place writeback, immutable inputs and repeated graphs pass exactly.
The existing 30-case qmm synthetic regression also passes.

**13/13 Debug and ASan/UBSan CTest** pass locally and natively on ARM64, with leak
detection. Native 33-row model-geometry PP/TG memcheck reports zero errors;
racecheck reports zero errors/warnings. These results are operator evidence,
not full-model quality, original-weight HC qualification or performance parity.

Three failed attempts are retained. The first test build exits 2 on two C
indentation warnings. Two subsequent seven-row decode attempts exit 2 on chunk
equality; extra diagnostics localize this to the down projection. The fixture
had submitted its operand copies on the default stream while computation used
a nonblocking stream. Instrumented execution of that fixture passed, without
establishing correct ordering. The final fixture explicitly orders every copy
on the computation stream and drains host transfers before reusing host storage.
All production numerical kernels are unchanged across the diagnostic/final
capsules. The exact equality requirement is retained.

The [verification receipt](benchmarks/2026-10-02/dgx-hc/verification.json) records
all actual command exits, source/binary identities, retained failures and
postflight. Source, builds and evidence stay in persistent LIE-owned paths on
the dedicated `.158`; the loaded reference process remains present. No weights
are loaded in this synthetic campaign and no clean throughput measurement is
claimed.

## Original-weight binding and native result — 2026-10-02

`include/lie/qwen_hc_weights.h` adds a C17 loading component without a CUDA or HTTP
dependency. It binds an explicit tensor stem, borrows the checkpoint index and
owns two or three affine4 views. Down/injection rows are stacked without changing
their quantized bits; up is read independently. Norm is required to be a finite
BF16 vector of `streams*dims` elements. Binding/layout read metadata only;
matrix/scale reads are blocking operations for the loading owner. Any failed
read invalidates its complete staging destination. Close bindings before index.

`lie_qwen_norm_detect` calibrates **all configured attention HC norm vectors**
with at most 16 MiB of payload and bounded stack scratch. It preserves the
pinned classifier thresholds: direct scales require at least 90% of layer means
above 0.5 and median in [0.75,1.5]; deltas require at most 10% above 0.5 and median
in [-0.5,0.25]. The C reader computes FP64 means/magnitudes and surrounds each
mean by a conservative F32-reduction interval using
`gamma_(wide+2) * mean(abs(values)) + 2^-120`, with `u=2^-24`. Classification
requires every possible mean within those intervals to produce the same result.
This deliberately refuses uncertain boundary cases rather than selecting a
convention from floating-point reduction order. Missing vectors, nonfinite
weights or ambiguous classification fail with the convention output unchanged.

Scale staging expands BF16 exactly to F32 and adds one only for the delta
convention. It accepts an unaligned destination and stores little-endian F32
bytes. This is loading/calibration, not CPU model forward or per-step overhead.
The actual checkpoint uses **direct scales**: 48 vectors, 983040 payload bytes,
median **1.04090347**, with median interval **[1.04026764,1.04153930]**.

All **ten original-weight cases** pass: layer-zero attention HC at 1/7/33 rows,
layer-zero MLP HC and final mixer at seven rows, each PP/TG. Attention/MLP read
4142080 HC bytes per arm, the mixer 4116480; each arm additionally reads the
983040 calibration bytes. Scale staging is 40960 bytes. The observed mixed-output
amplitudes are nonzero. The maximum aggregate projection/reduction error/bound
ratio is 0.294312; the maximum conditional nonlinear difference is one BF16 step,
within its declared tolerance. This aggregate ratio includes synthetic writeback
checks and must not be described as a per-projection or full-layer error.
Chunk, graph, in-place and immutable-input checks remain exact.

The 14 synthetic regression cases pass. **14/14 Debug and ASan/UBSan CTest** pass
locally and on ARM64 with leak detection, covering byte stacks, scale conversion,
scale/delta/ambiguous/nonfinite calibration, bounds and read failures. Original
attention HC at 33 rows passes PP/TG memcheck and racecheck with zero errors or
warnings. This does not independently qualify MLP/final-mixer instrumentation,
complete transformer-layer quality or target throughput.

The [original-weight receipt](benchmarks/2026-10-02/dgx-hc-weights/verification.json)
binds the 149-file capsule, all 36 native arms (exit 0), 147 hash-verified evidence
files and model identities. Postflight at **12:39:15 UTC** verifies 72 recorded
owned identities absent and the same lease free. GPU/platform peaks are 50/61 C;
minimum sampled MemAvailable is 11995750400 bytes. ACPI limitations, estimated
admission budgets and loaded-reference coexistence remain explicit.

## Provenance

CUDA HC arithmetic derives from family `qwen4_exp/cuda/glue.py` and the split-K
policy from family `qmm.py` at official TensorFold commit
`191188075bca56a7c71074a79375eb4c1cb22e1c`. Their source hashes are verified against
the retained audit. The full MIT contributors' notice remains in
`third_party/TensorFold-LICENSE`, with selected derivations in
`third_party/tensorfold-audit.json`. C17 contracts/composition and independent
GPU test oracles are first-party. No Python, PyTorch, Triton or TensorFold serving
runtime is linked into LIE.
The loading classifier derives its thresholds from the same pin's family
`reader.py`, with tensor names/shapes from `weights.py`. Both hashes were checked;
bounded I/O, interval ambiguity checks, ownership and byte staging are LIE-owned.

## Guarded HC readout

The additive `lie_cuda_hc_guard_enqueue` validates an immutable aligned U32
device guard against every used HC span. A nonzero guard suppresses all operand
reads and output writes in normalization, both qmm projections, activation and
mixing. TG uses the new explicit-partial qmm guard through all 32 slices.
The [complete attention-layer campaign](CUDA-ATTN-LAYER.md) checks the guarded
valid path with original weights and uninitialized blocked operands through
129 rows, with/without injection and in both modes. Completion/lifetime rules
are unchanged; a skipped readout has no valid new output.
