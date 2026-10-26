<!-- SPDX-License-Identifier: MIT -->
# HC MoE fixed-width component scope — R409

Run `lie-q2-hc-moe-fixed-width-20261026-r409`, frozen plan SHA256
`93b2427d3dfa3009cd9f2c9477ef96e4aee7db410f950b62b7b3b48ed1cf136e`.
This is a prepared synthetic qualification, not a model result or admission.

The sole change is compile-time hidden width2560 in the selected register-even
HC MoE operator. Native and candidate share the original numerical body,
F16 operands, F32 chains, normalization, next injection and output rounding.
The existing dynamic expert count, gate stride, token tail and in-place rules
remain. Fixed-width code also folds the normalization reciprocal; exact native
equivalence must be proved by the full-array gate rather than assumed.

One saved fixture executable, SHA256
`c9eb40c12a5f9cc71c4e1b57883b051b83559ee1e5c2a343fad41a01f92f591c`,
receives a masked identity check and one command bounded to180s. The complete
window is bounded to1200s, CPU100C. Actual complete loaded image SHA256 is
`815b85db5a45f67e259c09f4f1d815ad60932ebc9db356a103f6359d860b8e0a`.
Both selected functions must bind this image after timed work.

Required checks:96 complete parent/candidate array pairs, independent FP64
witnesses,32 timed-array checks,34 invalid bindings and three changed-input
graph replays with two continuations. Row counts include16/17/95/96/127/128/
2047/2048/2049; used experts1/10/32; gate stride513, four streams and three
injection parts. Canaries and in-place operation remain mandatory.

Time the complete2048-row operator with HIP events: two continuations per arm,
two declared warmup pairs and six measured pairs in alternating AB/BA order.
Retain every sample and both first-arm strata. Copies, reset, numerical review,
graph checks and image capture are outside the timed interval. There is no
minimum-gain threshold and no automatic model promotion.

The predecessor R407 is independently closed: strong
`95741e44e30d47ddd32cb4f1659ef8500843e77c268c26758a861bea0a6b5c8f`,
release `0f846cf852697ec5b77759c53af454eacfc4f0975ff19c1b799412845a56431b`.
Fresh boot, exact registry tail, empty KFD, model stat, memory/disk and CPU
checks passed at freeze and repeat before stage. Leases=[] with the owner's
five-FD waiver; no waived-lock acquisition or release is claimed.

The keeper owns collection/hash, unchanged independent CPU review, strong
process/group retirement and release. Two external scans and an identical
CPU replay of the retained remote full-array archive follow. Local collection
contains metadata and images; no local full-array copy is claimed. Stop on
first failure. No model inference/hash/copy/conversion, remote build/install,
tuning, foreign cleanup, service change, MTP resumption or future grant.
The normal model reference remains R406 during this separate qualification.

[Frozen plan and source bindings](../../../../../development/validation/qwen-hc-moe-fixed-width-component-plan-2026-10-26.json).
