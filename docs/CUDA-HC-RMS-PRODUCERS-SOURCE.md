<!-- SPDX-License-Identifier: MIT -->
# Complete HC, RMS and stream-add producer source

This source increment follows `4205d00e` on `feature/dgx-spark`. It continues
the selected single-GPU affine4/group32 Qwen text conversion against frozen
TensorFold v0.6.1 `17c73e189f5e6a5304cda7ea37f086f9c49b4788`.
Configuration, build, preparation, tests, sanitizers, SDK/GPU/model and remote
execution remain postponed by the owner's explicit instruction. This document
records manual source correspondence, not numerical or performance acceptance.

The [following fused HC increment](CUDA-HC-FUSED-SOURCE.md) extends the private
transport with a shared producer and restores the fused bodies. Descriptions
below retain this preceding separate-producer checkpoint's exact scope.

## Original retained RMS and addition lowering

The already-retained original cache under
`evidence/collective-mtp-primitives-dev-r1/original-cache/` provides the actual
selected TTGIR, PTX and compiler metadata. They were read as text; no compiler,
disassembler or original process ran for this increment. RMS groups2560/10240
use eight adjacent values per lane, BLOCK4096/16384 and four/eight warps.
Stream addition uses four adjacent values, BLOCK256 and two warps.

| Producer or boundary | Current native source |
| --- | --- |
| RMS BF16 input | Complete eight-channel producer, aligned `ld.global.v4.b32` |
| RMS F32 scale | Two complete four-channel producers per input vector |
| RMS normalized pair | `mul.f32x2` by inverse RMS, then by scale, then `cvt.rn.bf16x2.f32` |
| RMS output/group32 sum | Packed eight-channel output; sums consume the same rounded BF16 values |
| Stream-add embedding/hidden | Complete four-channel BF16 producers; embedding loaded once per lane |
| Stream addition/output | Two original `add.bf16x2` operations and packed four-channel stores per stream |

Input square-FMA order, warp/cross-warp trees, reciprocal/epsilon FMA,
sqrt.approx/div.full helper and adjacent-eight group32 sum order remain.
The selected source retains its existing uniform finite checks and fault
publication. Stream addition keeps all results until the existing CTA-wide
finite check, whereas the original body stores each stream within its loop.
That additional guard and register lifetime remain explicit native differences.

Original metadata reports shared512/2048 bytes for RMS2560/10240 and zero for
stream add. Native RMS still declares only its existing four/eight F32 scratch
slots. No identity of generated storage, registers, spills, compiler FTZ or
subnormal arithmetic is established. Packed F32 math here targets the selected
SM121 path; older-platform or generic-group acceptance is not inferred.

## Separate HC producers in the actual text model

`hc.cu` now reads and writes complete four-channel vectors for separate
writeback, norm512, selected act320 and mix. Slot/partial loops feed four
independent channels together while preserving each channel's ascending slot
or partial order, explicit F32 FMA/add and BF16 boundaries. Writeback retains
the original BF16 residual FMA; the raw hidden BF16 operand is unpacked without
an extra floating conversion. PSS square/reduction order remains.

Normalization retains the same ordered PSS sum, shared inverse/barrier and
two rounded F32 multiplies. Selected activation retains prefill BF16 input or
the ordered32-part F32 sum and its BF16 boundary, then division/SiLU/BF16.
Injection remains the original separate stream-indexed producer. Mix retains
the ordered stream sigmoid/BF16/product/add/division/BF16 flow and group sums.
The generic activation fallback and fused HC numerical bodies are unchanged.

These complete HC producers reach actual serial/prompt/collective forward and
the final mixer through existing shared C17 enqueue paths. RMS and stream-add
are currently called by the existing MTP input-stage composition only; this
increment does not change or accept the other fork's MTP/vision integration.
It is not evidence of an AR prefill gain from the RMS kernel.

HC producer correspondence here uses frozen Python source and the existing
native adjacent-four layout. Actual original HC producer TTGIR/PTX was not
read for this increment; generated HC producer identity remains open.

## Shared transport and ownership

The private MIT `bf16_vector.cuh` transports raw BF16 words and packs explicit
round-to-nearest pairs. Aligned16/8 vectors use explicit global vector loads
and stores. Four-byte and two-byte BF16 fallbacks retain the admitted loan
alignment; F32 fallback retains four-byte alignment. RMS odd input strides
remain admitted. Whole-vector masks precede pointer formation and masked
loads/stores; admitted dimensions make the live vectors complete.

Grids, source shared declarations, guards, public ABI layouts and State stay.
No allocation, stream, event, wait, HOST worker or reactive owner is added.
This numerical helper remains private to the shared engine, independent of
HTTP. Original Apache/MIT notices remain on derived numerical bodies; the
first-party transport helper is MIT.

[Source identities and exact remaining gates](../third_party/tensorfold-hc-rms-producers-source-audit.json)
bind this increment. Generated layouts/math/resources and aligned fallback
behavior, whole-model State/logit/token parity and matched long-context
performance remain deferred. No speedup or whole-engine parity is claimed.
