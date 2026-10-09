<!-- SPDX-License-Identifier: MIT -->
# Shared Triton FP32 numerical source, 2026-10-08

This increment follows `b2097e06` and covers GPU arithmetic in the selected
single-GPU affine4 Qwen path. Chat templates, Jinja, prompt tokenization and
frontends are separate client work; the engine comparison uses identical
prepared physical token IDs. Build and test execution remains postponed by
the owner. This is source conversion, not numerical or performance acceptance.

## Original operations and lowering

Frozen TensorFold `17c73e189f5e6a5304cda7ea37f086f9c49b4788` implements
`glue._bsig` as `1 / (1 + tl.exp(-x))` and `_bsilu` as
`x / (1 + tl.exp(-x))`, each rounded to BF16 and converted back to FP32.
The HC activation first rounds the stream-scaled input; injection rounds the
sigmoid before multiplying by two. HC mix rounds the sigmoid and product
before the ordered stream sum and final stream average.

The independently retained official Triton NVIDIA elementwise lowering at
`f797708c0626e5f9840ca5b0a98790e2c7cb09ad` specifies:

| Operation | Retained FP32 lowering | Shared numerical source |
| --- | --- | --- |
| `exp(x)` | FP32 multiply by FP32 log2(e), then `llvm.nvvm.ex2.approx.f32` | Explicit RN multiply by `0x1.715476p+0f`, then `ex2.approx.f32` |
| `x / y` | `llvm.nvvm.div.full` | `div.full.f32` with the original numerator and denominator |
| Sigmoid | `1 / (1 + exp(-x))` | FP32 exp, RN denominator add and full division |
| SiLU | `x / (1 + exp(-x))` | Same denominator and direct division of x |

The helper does not add an FTZ suffix or any BF16 rounding. It does not
replace SiLU division with multiplication by sigmoid. Actual installed
lowering, contraction and device behavior remain deferred acceptance gates.

## Actual source selection

`kernels/cuda/triton_f32.cuh` is a private reusable numerical helper included
by existing native kernel translation units. No HTTP-specific path, interpreter,
SDK compilation or new public ABI is introduced.

| Native caller | Source change |
| --- | --- |
| `hc.cu` | Separate activation/injection/mix sigmoid and SiLU replace `__expf` and ordinary denominator division; the general scalar stream divisor also uses full division. Selected S4 scaling keeps the existing RN quarter multiply. |
| `hc_fused.cu`, `hc_tiled.cuh` | Existing fragment and actual selected paired tiled up/mix gates use the shared sigmoid before their original BF16 round. |
| `hc_prefill_upmix.cu` | Existing explicit exp/div sequence delegates to the shared helper, retaining its BF16-rounded wrapper. |
| `attention.cu` | Existing exp/div wrappers share the same implementation. The captured H32 reciprocal/FMA normalization remains a separate specialized operation. |
| `ple.cu` | Existing approximate exp/full-div wrappers share the implementation; root and BF16 gate/conv boundaries stay. |
| `moe.cu` | Existing original-router exp/full-div wrappers share the implementation; top-k order and weight rounding stay. |

The original CUDA GDN and expert kernels use CUDA `expf`, ordinary division
and, where applicable, `log1pf`. Their native implementations retain those
operations. This source change applies to Triton-derived operations rather
than globally substituting every exponential in the engine.

## Shared normalization extraction

The initial source increment added `sqrt_approx_ftz`, `inverse_rms_fma`
and `inverse_rms_divide` to the same private helper. Subsequent inspection of
the executed original QSA pool cubin corrected that caller's initial binding:

| Callers | Retained sequence before reciprocal |
| --- | --- |
| HC normalization and RMS via `hc_reduce.cuh`, PLE gate/convolution, QSA pooling | RN FMA of total and the original FP32 dimension reciprocal with epsilon, then `sqrt.approx.ftz.f32` |
| Attention preparation | `div.full.f32(total, dims)`, RN addition of epsilon, then `sqrt.approx.ftz.f32` |

The retained Python source and original `_ple_gate.ptx`
(SHA-256 `023ccee3b483534c8b234894d6b118c9053347c49680e25b2b0b8a574a3d29a6`)
and `_ple_conv.ptx`
(SHA-256 `5e1823ee49c63f708eb965681e643494738797ba481a4b7cea2aa19aacd9b817`)
express separate mean division and epsilon addition. A subsequent read-only
disassembly of the hash-verified original cubins shows that PTXAS folds these
into `FFMA` with `0.00039062500582076609135` before `MUFU.SQRT` and
`MUFU.RCP`. The native PLE gate and convolution therefore retain
`inverse_rms_fma` at all four call sites. A temporary PTX-only source change
in `7c8efc93` is reversed after checking the executed original instructions.
The historical extraction receipt remains unchanged, and current native CUDA
compilation and numerical acceptance remain open.

The source helpers finish with `div.full.f32(1, root)`; PTXAS may lower this to
the original cubin's reciprocal instruction. HC/RMS launchers still provide
their existing reciprocal. Preparation
retains dynamic head width128/256; pooling retains128. The square-reduction
contraction was corrected in both kernels; their BF16 primary/partner
boundaries and complete operand producers are unchanged. QSA means and final
score divisions reuse the shared divide.
PLE's signed-root gate reuses the shared approximate root; its constant
`sqrtf(dims)` score scaling remains separate.

The retained original `_prep_row` and `_pool_block` sources express
`1 / sqrt(sum / width + eps)`. The helper now selects the executed contraction
observed in the inspected cubin for each caller; the Python expression alone
does not determine the contraction.
Actual original/native instruction and rounding correspondence remains part of
the postponed campaign. At the initial source extraction, historical cache
paths were absent locally; later read-only inspection of existing `.158`
artifacts supplied the cubin findings below. No compiler/model execution was
used. [Extraction identities](../third_party/tensorfold-normalization-source-audit.json).

A later read-only retrieval of the already cached, hash-matched SM121
`_attn_prep.ptx` resolves the **PTX-level preparation sequence** for one
original specialization. Its reduced squared sum is divided by the dynamic
head width (128 or 256) with `div.full.f32`, epsilon is added, the result uses
`sqrt.approx.ftz.f32`, and the reciprocal uses `div.full.f32`. This is the
sequence in `inverse_rms_divide`, so no speculative FMA replacement is made.
Following the width, reduced sum and epsilon register origins through the
complete cubin identifies `MUFU.SQRT` at offset `0x2df0` as this same RMS
root, despite interleaved trigonometric work. PTXAS scales numerator and
denominator together for reciprocal range, then multiplies the reciprocal
width by the sum, adds epsilon and takes the root; a later reciprocal supplies
the inverse. The current native cubin, exact values and other
specializations remain open.
[PTX dataflow and actual read exits](benchmarks/2026-10-09/attn-normalization-ptx-readonly.json).

Full read-only disassembly of the same original cubin identifies a separate
local reduction difference: each lane's four projected BF16 values feed one
FP32 `FMUL` for x1², then dependent `FFMA` instructions for x0², x2² and x3².
The native preparation kernel previously forced a separate multiply/add for
x3². It now uses an explicit `__fmaf_rn` for that last term, retaining the
same x1/x0/x2/x3 order and the existing inter-lane butterfly. This is a
source correction to match executed original arithmetic, with current native
compilation and exact values still unverified.

The separately inspected original `_pool` cubin executes `FMUL` followed by
three dependent `FFMA` operations for each lane's four BF16 pooling means
(offsets `0x06a0`–`0x06f0`), then the 16/8/4/2/1 butterfly. The native pool's
last square previously used a separate multiply/add; it now uses `__fmaf_rn`.
The original reduced sum enters `FFMA(sum, 0.0078125, epsilon)` at `0x24e0`,
immediately followed by `MUFU.SQRT` and a later reciprocal. The native pool
therefore selects `inverse_rms_fma` with the exact FP32 `1/128` constant. This
is a correction to the previous source-only assumption that pooling shared
preparation's separate division/addition. The hash-matched original `_pool`
PTX spells the mean additions as `add.rn.f32.bf16`, with an FP32 result and
a BF16 source operand, followed by `div.full.f32` and one BF16 round. The
original cubin's `FHADD.BF16` mnemonic alone did not prove a BF16 accumulator;
the pinned Python/compiled-PTX mean types now agree. Current native SASS and
exact values remain unverified.
[Original-cubin receipt](benchmarks/2026-10-09/qsa-pool-cubin-readonly.json).

## Contracts and provenance

The new helper is first-party MIT. The retained compiler reference carries its
MIT license. Existing TensorFold-derived callers keep their MIT AND Apache-2.0
markers and capsule LICENSE/NOTICE. No retained compiler source is linked or
installed. [Source identities](../third_party/tensorfold-triton-f32-source-audit.json).

Public C17 ABI, persistent State/KV, resident weight/layout ownership, stream
guards, scratch loans and reactive scheduling are unchanged. No event, wait,
HOST allocation, worker, metric or tensor shape is added. The selected HC
paired raw-input pipeline and original BF16 cast positions remain in place.

## Deferred acceptance

The original stack records `3.7.1+gitf797708c.nv26.7`. The upstream compiler
pin identifies a source reference; it does not prove absence of NVIDIA wheel
changes or identity of generated PTX/SASS, FTZ, contraction, register use or
resource cost. All current source remains uncompiled/unrun.

The remaining selected-path operation/launch review precedes the grouped
build, HOST/sanitizer/SDK and GPU/model campaign. That campaign must compare
intermediate tensors, State/logits/tokens and matched repeated PP/TG on the
same physical IDs and configuration. No parity, speedup or reactive gain is
inferred from this source change. [Source checkpoint](benchmarks/2026-10-08/triton-f32-source/checkpoint.json).
