# CUDA hyper-connections

The optional `lie_cuda_hc` library composes hyper-connection readout from C17:
per-stream RMS normalization → down projection → SiLU/injection → up projection
→ stream mixing. A separate writeback accepts a BF16 branch, ordered MoE slots,
ordered F32 partials, or no branch. This supplies operators for the future Qwen
graph; original HC weight binding and a complete transformer layer remain work.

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
delta normalization conventions remains a model-loading responsibility. PSS,
mixed activations and projection scratch are dispatch data, not prefix state.

## Arithmetic

Writeback rounds the combined branch to BF16, rounds branch × injection to BF16,
then rounds the residual addition to BF16. MoE slot combination uses explicit
F32 FMA in slot order; partial-slice combination uses ordered F32 addition.
The port compiles HC with `--fmad=false` and retains explicit FMA only where
specified. It reduces each 256-element sum of squares through a balanced tree.

Normalization sums those chunks in order for each stream, applies RMS and the
scale, and stores BF16 plus 32-element F32 group sums. Decode down uses explicit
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

The current readout uses **five kernel submissions**. The pinned reference's
small-row fused normalization/down and up/mix path remains a performance gate.
An enqueue-only C interface and graph capture are useful integration primitives,
but do not establish a reactive speedup or target throughput.

## Qualification design

`test-cuda-hc` runs only through explicit leased GPU admission. It uses synthetic
activations, scales and raw affine4 weights, including the model's 2560/4/320
geometry, a final mixer without injection, and smaller/wider stream variants.
There is no original-weight HC forward or CPU model forward in this campaign.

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

## Native result — 2026-10-02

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

## Provenance

CUDA HC arithmetic derives from family `qwen4_exp/cuda/glue.py` and the split-K
policy from family `qmm.py` at official TensorFold commit
`191188075bca56a7c71074a79375eb4c1cb22e1c`. Their source hashes are verified against
the retained audit. The full MIT contributors' notice remains in
`third_party/TensorFold-LICENSE`, with selected derivations in
`third_party/tensorfold-audit.json`. C17 contracts/composition and independent
GPU test oracles are first-party. No Python, PyTorch, Triton or TensorFold serving
runtime is linked into LIE.
