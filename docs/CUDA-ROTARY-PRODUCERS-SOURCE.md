<!-- SPDX-License-Identifier: MIT -->
# Original preparation and QSA operand producers

Following `54760ef5`, the selected preparation and QSA source restores
original partner loading/normalization before the shared rotary helper.
Reference bodies are frozen TensorFold v0.6.1 `glue.py._prep_row` and
`attention.py._pool_block/_scores` at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`. This is an uncompiled source
conversion; no configuration, build, test, SDK, GPU, model or remote process
ran. Tests remain postponed by the owner's explicit instruction.

## Complete source sequence

| Stage | Original and current native source |
|---|---|
| Preparation input | Read live projected Q/K/indexer channels; raw indexer-key copy remains separate. |
| Preparation RMS | Reduce the original head's squares and derive one reciprocal norm. |
| Preparation primary | Multiply input by reciprocal norm, then its weight; round to BF16 and return to F32. |
| Preparation partner | Read the projected partner and its weight again; use the same reciprocal norm with an independent BF16 boundary. |
| Pool mean | Read each of four cache rows; ordered additions, divide by four, BF16 round and promote. |
| Pool RMS/primary | Compute reciprocal norm from that mean, then original scale multiplication and BF16 boundary. |
| Pool partner | Read and average all four partner cache rows again; apply the same reciprocal norm and the partner's own scale/BF16 boundary. |
| Rotation | Feed primary and independently prepared partner to the existing shared RoPE helper; retain the output BF16 boundary. |
| Quantization/store | Preserve query H32 and BF16/KV8 K/V preparation, raw indexer copy and guarded output rules. |
| Scores | Retain the complete64x128 key register tile, reuse each of four query heads, then original ordered dot/reduction/ReLU/head sum/division. |

The preceding native partner shuffle reused a normalized neighboring channel.
The new source explicitly expresses the original partner producer in both
bodies. It does not assert that the installed compiler must emit two separate
physical reads: access elimination/reordering must be checked on actual
generated original/native code in the deferred campaign.

For a lane's four-channel group starting at `column`, the partner starts at
`column+32` below32, `column-32` below64, and `column` otherwise. Preparation
uses the original live128/256 head width; masked indexer lanes form no load
beyond their head. Pooling uses all128 channels and only complete four-row
blocks, anchored at their first position. Existing absolute rotary history and
native validation remain explicit additions; current image/vision qualification
is outside this selected text increment.

## Vector input and span contract

Preparation and pooling read four BF16 channels as an eight-byte native vector
when aligned. Public four-byte-aligned views use two word loads. Preparation
covers raw indexer input, primary, partner and K/V value producers. Pooling
retains the four input row vectors before ordered mean arithmetic, independently
for primary and partner; its guarded four-channel output uses the same wide/
two-word choice.

Scoring reads eight BF16 channels as a sixteen-byte native vector when aligned,
or four words for a four-byte-aligned view. Consumed key blocks are masked
before pointer/load formation; invalid blocks get raw positive-zero words.
The established64-block/four-warp layout, eight rows per register group and
eight channels per half-warp lane stay. This describes native source producer
widths, not newly accepted original instruction widths or memory bandwidth.

Subsequent original-cubin inspection corrected the preparation and pool
four-square FMA contractions and the pool's fused `1/128` mean/epsilon;
the preparation mean retains its separate full division and epsilon add.
The shared rotary math binding, BF16 boundaries, guards, MODE/BITS selection,
kernel grids and shared arrays remain. Complete input/partner tiles can change
register live ranges; registers, spills, occupancy and access cost remain
unaccepted.

A later source increment carries the primary and independently loaded partner
normalizations through the shared `bf16_vector::scale_round_pair` helper. It
performs two ordered FP32 multiplies and one paired BF16 conversion for each
adjacent channel pair, matching the pinned source expression and rounding
boundary. SM100+ uses packed FP32x2 instructions; earlier targets keep ordered
scalar FP32 operations. Correspondence with the original generated normalization
instructions, CUDA compilation, values and speed remain open.

The subsequent final-publication source follows `_prep_row`'s actual
`out.to(float32)` uses. Quantized Q promotes rounded BF16 output for H32 and
quantized K promotes it for KV4/KV8 coding; BF16-cache Q/K and index queries
store the already rounded words without a promotion. LIE checks each final
BF16 exponent directly before publication, equivalent to the previous
promotion plus `isfinite` for every BF16 encoding. The quantized branch keeps
its required BF16-to-FP32 boundary and numerical operations. The later
[grouped CUDA build](benchmarks/2026-10-09/mlx-bf16-guard-build-r1.json)
compiles and links this edit; generated instruction, model-value and fault
correspondence remain open.

## Actual callers and remaining gates

The shared private preparation body serves serial, storage and multi callers;
the shared pool body serves combined, pool-only, storage and multi callers.
Existing C17 block/storage/multi composition uses those entries before the
same selection and attention consumers. No HTTP code or separate benchmark
implementation supplies these producers. C17 reactive submission, completion,
resource/State ownership, host workers, allocations, streams and public ABI
remain intact.

Current original/native generated access widths, complete producer packing,
RMS reduction and math/FTZ/trig correspondence, masked tails and borrowed
four-byte-aligned views require grouped acceptance. Full current model
intermediates/tokens and matched repeated long-context PP/TG remain open.
Historical pool/score/model receipts qualify only their recorded preceding
sources; no numerical equivalence or throughput gain is inferred here.

[Source derivation](../third_party/tensorfold-rotary-producers-source-audit.json),
[conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist),
[shared rotary helper and math boundary](CUDA-ROPE-SOURCE.md).
