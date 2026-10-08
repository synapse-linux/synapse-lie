<!-- SPDX-License-Identifier: MIT -->
# Complete HC decode producers

Following `657606b1`, this increment translates selected affine4 text decode
from TensorFold v0.6.1 `qwen4_exp/cuda/qmm.py` at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`. Builds, preparation and all
tests remain postponed. Original source and native diffs were manually read;
no project verifier, SDK, GPU, model or remote command ran.

## Normalization and down projection

Each 16x32 input group now has complete four-adjacent-channel H/scale
producers: row=`warp*4+lane/8`, first=`(lane%8)*4`. Ordered PSS and the existing
inverse helper precede two rounded F32 products and one BF16 cast. The same
raw BF16 vector supplies NORMED, the existing swizzled MMA stage and group32
sums. Eight lanes reduce each row with adjacent-four sums and XOR4/2/1.
This preserves the logical tree of the preceding scalar layout's four-value
local sum and XOR16/8/4; it does not establish generated equivalence.

Selected D2560/S4/LOW320/SK32 has ten groups per slice. Original SHAPES16
uses GPI2, four warps and three stages for both N324 and N320. Native source
now spells five outer iterations with two statically unrolled ordered groups,
instead of ten single-group loop iterations. Selected up/mix uses the same
GPI2/ten-group decomposition; generic dispatch retains its preceding GPI1.
MMA, scale/bias FMA, ordered groups/partials and slice-within-stream policy stay.

Padded PSS rows contribute zero and now still compute their inverse from
epsilon, as in the original. Global normalized rows/stores remain masked;
all padded lanes participate in shared producers and reductions.

## Up projection and stream mix

Complete four-value rounded UP producers now precede two complete BF16-pair
NORMED loads, optional native UP scratch stores, BF16 sigmoid/product and
ascending-stream F32 addition. The current MMA register ownership remains;
no assumption about the original compiler's implicit gate layout is made.
Already rounded BF16 values are stored directly without a second conversion.

Original masked activation-group sums use `other=0`. The preceding native
stage copied the last valid row into padded XS rows. It now zeroes those
shared entries and reads only actual rows, preserving original padded input
semantics without another synchronization or global loan.

After stream reduction, the complete BF16 mixed tensor is retained in the
retired stage arena. Paired MMA writers publish the 16x32 BF16 tile; the
existing CTA barrier precedes blocked four-value readers and group32 sums.
This replaces the preceding final F32 scratch conversion. BF16 transport
occupies1024 bytes rather than2048; declared stage arenas remain unchanged.
No compiled allocation or performance reduction is established.

## Ownership and remaining acceptance

Private MIT pair/vector transport is reusable across numerical models. CUDA
numerical derivation retains MIT AND Apache-2.0 and upstream notices. Public
ABI1/State, C17 reactive flow/resources, workers, guards, span/stream lifetimes,
grids, declared shared sizes, current barriers, eligibility and fallback stay.
There is no new host wait, event, allocation or publication owner.

No matching original HC decode compiler text was found in the inspected
historical fusion/tiled archives. Native B-fragment packing/padded parameters,
swizzle, cp.async schedule and implicit MMA/gate/shared conversions remain
explicit mappings requiring original/native correspondence and acceptance.
Current register/spill/resource/hazard/math checks, full State/logit/token
parity and matched long-context performance remain deferred. Native text and
original-model client/HTTP integration still require completion.

[Derivation and current source identities](../third_party/tensorfold-hc-decode-producers-source-audit.json).
[Conversion and deferred qualification checklist](ALGORITHM-PARITY.md).
