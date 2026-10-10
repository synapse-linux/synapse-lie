<!-- SPDX-License-Identifier: MIT -->
# Original logprob integer selection and collector — source WIP

This source follows0085381c on feature/dgx-spark. It supplies missing signed-I64
numerical bindings and the concrete shared HOST collector needed by original
raw-target capture. It does **not yet connect a complete logprob GPU provider
to inference**. No compile/test/sanitizer/SDK/GPU/model/performance run occurs.
Functional blocks precede grouped checks, per the owner's instruction.

References: frozen TensorFold17c73e18 cuda/logprobs.py and
engine/probabilities.py, plus retained official PyTorch
9186a08b2c12b534aa935ca92e3f94834939c06a SortingRadixSelect.cuh, NumericUtils.h,
Sort.cu and NumericLimits.cuh. Frozen source/license bytes stay unchanged.
logprob_i64_source.json records retained files/selected texts and transforms.
First-party collector/control is MIT; attributed CUDA bindings/traits retain
MIT AND BSD-3-Clause and their upstream notice. Source audit is not execution.

Raw logprobs construct signed-I64 composite keys from FP32 ordering and token
IDs. F64 conversion loses low bits; interpreting keys as doubles changes
ordering. New topk_i64 entries use original integer radix conversion and eight
passes, with existing single/multiblock selection and count scans. New sort_i64
entries bind typed SDK occupancy/CUB queries and original small bitonic/warp,
medium radix and backup sorts. Integer min/max padding and original integral
_isnan complete the previously float/double-only bindings. Existing floating
expressions and pinned numerical bodies stay unchanged. Ordered I64 top-k
retains selection, sort, existing-ID gather and separate ID/value copies;
no full-key-sort shortcut or fused substitute.

Existing ABI1 layouts stay unchanged. Eight-byte geometry is shared; typed
entry points establish I64 rather than F64. Callers must consistently use I64
SDK query/validation/execution; storage descriptors alone do not identify C++
scalar type. Queries stay outside inference. Execution adds no allocation/
query/readback, thread, event, queue or wait. Partial failures retain existing
ownership contracts. Six existing HOST fixture sources gain inert I64 link
endpoints only; no DEVICE data, integer numerical selection or qualification.

probabilities.h ABI1/lie_probabilities implement original add/emitted metadata
for completed F32 chosen/alternative scores and I64 alternative IDs. Bounded
storage represents the absolute-position dictionary over [start,start+count),
with top capacity min(requested_top,vocabulary). Product/sum/budget checks
precede allocation. No CPU logits/neural/reduction computation occurs.

add processes rows in order, ignores outside-range positions before examining
alternatives, requires finite chosen/all supplied scores and equal strict
ID/score lengths, then checks replay rows numerically. +0==-0 matches Python
float equality. Changed chosen ID/score or alternative count/IDs/scores fails.
Earlier rows survive a later-row failure, matching the original loop. Inputs
must be disjoint from owned storage; no hot allocation/callback/clock/HTTP/RNG.
emitted requires every first-n position, then matching emitted IDs. Rows/inner
alternatives are borrowed until add/close; refusal preserves the result pointer.
Provider holds prevent premature close. Future continued Streams must share
this collector, as original continued() does, rather than carry a CopyIndex.
This is a concrete shared API, not a current inference provider/serving claim.

Complete raw capture still needs original Triton _parts/_finish FP32 trees,
tiles1024/four warps, accepted strided/selected rows and batching
max(1,128MiB//(48*vocab)). Main sampling LSE is not a substitute. Key construction,
gather/subtraction and original chosen→top-score→top-ID HOST frontiers must
connect collector.add BEFORE commit/advance/take. Optional capture callbacks
are not complete providers. Installed lowering and actual same-queue provider/
controller placement remain work; no guessed reduction or placeholder success.

Grammar, pre-forward constraint.window/decode masks and configuration/single-
engine branches also remain before grouped verification. Then perform one
coherent rebuild and focused lifetime/parser/metric/control/sanitizer pass,
qualify installed SDK/numerical order/reduction/full-model State/logit/token/
native fit/fault/pressure under fresh global admission/ownership/lease, and
compare matched repeated startup/warmup/performance. Terminal Bench last.
No model/download/hash/conversion/fetch/install/tuning/reference restart or
remote action occurs. Archive/exits/failures: evidence/logprob-components-dev-r1.
The [receipt](benchmarks/2026-10-07/logprob-components-source/verification.json)
distinguishes these concrete components from incomplete capture.
