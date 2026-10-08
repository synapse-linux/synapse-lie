<!-- SPDX-License-Identifier: MIT -->
# Complete fused HC source conversion

The subsequent [decode-producer increment](CUDA-HC-DECODE-PRODUCERS-SOURCE.md)
replaces scalar normalized producers and final F32 mix transport, and restores
selected GPI2 loops/padded XS. Native packing/staging/gate mappings still need
original correspondence; decode statements below retain this earlier scope.

The subsequent [producer-phase increment](CUDA-HC-PHASES-SOURCE.md) completes
whole-tensor sequencing and raw rounded-BF16 output retention. Compiler-artifact
discovery statements below describe this earlier increment only.

Following `7fe93b1a`, this increment continues selected single-GPU affine4
Qwen text conversion against frozen TensorFold v0.6.1
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`. All configuration, build,
preparation, tests, sanitizers, SDK/GPU/model and remote execution remain
postponed by the owner's explicit instruction. This is a manual source
conversion, not qualification or a performance result.

## Prefill upmix

Original `hc_upmix.py._upmix` performs the complete ordered BF16-weight MMA
chain, rounds the accumulator to BF16 and explicitly converts from
`NVMMADistributedLayout([2,0],[2,4],[16,8])` to
`BlockedLayout([1,4],[4,8],[8,1],[1,0])` before gate/mix arithmetic. The preceding
native source kept gate/mix in MMA registers and only exchanged the final mixed
F32 tile for group sums. The current source restores that original intermediate.

Every MMA owner publishes both adjacent rounded BF16 values into the complete
32x128 tile using the retired staging arena. A CTA barrier precedes blocked
readers. Their row is `warp*4+lane/8`, first column `(lane%8)*4`; four register
waves add32 columns each. These are the original sixteen channels per thread,
with four adjacent channels in each wave. Optional UP output and NORMED input
use complete four-channel global producers. Gate BF16, product BF16 and
ascending stream F32 additions retain their boundaries.

Reader retirement precedes next-stream stage reuse. After the final stream,
mixed BF16 stays in this blocked layout. Each eight-lane group reduces four
adjacent values per lane directly, matching the original grouped layout
`[1,1,4]/[4,1,8]/[8,1,1]`, and complete vectors store MIXED. The final F32
scratch exchange is removed. The private MIT transport header now includes a
shared four-channel load with caller-guaranteed eight-byte alignment; its
existing global two/four/eight/sixteen-byte alignment paths stay.

The existing declared arena remains16384 bytes, including its preceding F32
tile floor. The BF16 conversion occupies8192 bytes within that same arena.
One publication barrier is added per stream and the former final F32-scratch
barrier is removed. Actual original/native synchronization, shared layouts,
registers/spills and compiled footprint remain unaccepted.

Stream counts1/2/4/8 are now compile-time dispatch. Selected D2560/S4/LOW320
are constants, including K10 groups and original two-stage/eight-warp geometry.
Generic admitted dimensions/low ranks retain runtime shape fallback. The same
grid `[ceil(rows/32),dims/128]`, STORE_UP variants, guard and masks remain.
Padded rows participate in shared publication and group reductions, while
global operands/stores remain masked. No new arena or completion owner exists.

## Fused writeback/normalization

`hc_fused.py._write_norm` already specifies four adjacent values per lane.
Native branch, ordered F32 partials, ordered weighted BF16/F32 slots, residual
H and normalization scale now have complete four-channel producers. Packed
BF16 HOUT/NORMED stores follow the original rounding boundaries. Each channel
retains its ascending partial/slot F32 add/FMA order; the raw hidden BF16 value
remains the residual-FMA operand. Dimensions divisible by256 ensure whole-vector
masks before pointer formation. Two-byte BF16/four-byte F32 fallback loans stay.

Existing PSS square-FMA/two-warp chunks, ordered chunk totals, inverse-RMS,
group32 reductions, barriers, PAD/mode/stream/slot/partial source dispatch and
Mode0 exact-alias omission stay. Distinct HOUT and native BF16/F32 slot formats
remain explicit LIE additions; this increment does not change their contracts.

## Decode normalization/down and up/mix

Frozen `qmm.py` selects BM16/BN64/SK32/four warps/three stages for both
324x10240 and320x10240 down matrices. Native selected D2560/S4/LOW320 now
retains SK32 and injection presence as source constants. Up/mix retains
D2560/S4/LOW320 and the original four-warps/three-stage DB32 geometry.
PSS addition and normalization/product/stream arithmetic now name explicit
rounded F32 operations. Original ordered groups/MMA/scale/bias FMA, BF16
boundaries, scratch outputs and slice-inside-stream eligibility stay.

Native packed/padded weight representation, asynchronous stage lowering,
scalar normalized producers and MMA-register decode mixing are existing
explicit mappings; their actual original generated correspondence remains
open. Generic eligible shapes retain their runtime dispatch. No claim of
complete generated decode producer identity follows from constants alone.

## Actual ownership and remaining gates

Existing shared C17 HC/prompt/collective callers reach these bodies. Original
eligibility, startup byte checks, cached fallback and failed-drain refusal stay;
no gate is relaxed. No HTTP, ABI/State, resource-policy, worker, queue, event,
HOST wait or allocation change is introduced. MTP/vision fork integration stays.

Original bodies were read from frozen source. No original HC generated artifact
was read for this increment; local cache discovery found no matching loose
TTGIR/PTX. Historical qualified archives/receipts retain their source scope.
[Derivation and current identities](../third_party/tensorfold-hc-fused-source-audit.json)
record current source-only progress. Generated math/layout/resource/hazard and
fallback acceptance, whole-model State/logit/token parity and matched
long-context performance remain deferred. Whole-engine parity is still open.
