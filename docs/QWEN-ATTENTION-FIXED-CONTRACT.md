<!-- SPDX-License-Identifier: MIT -->
# Attention caller-surface qualification contract

The shared C17 `lie_qwen_attention_fixed_surface_select` reuses the existing
fused-QKV admission. It admits only ordinary 2048-row prefill with Q8_0 weights,
K2560/M13312, 24 query/2 KV heads, dimension256/rotary64, sufficient half-input
columns and batch capacity, and no prepared projections. The executor supplies
its existing ordinary-session semantic gate, excluding MTP, speculation,
steering, tracing and vision. That gate is independent of indexer optimization
enablement despite its historical `ordinary_indexer_prefill` parameter name.
No session signature or context/KV ownership changes.

`lie_hip_qwen_f16_attention_fixed_surface` borrows the same weights, F16 input,
72-byte `lie_qwen_attention_projection_output` descriptor and stream as the
native entry. Q/gate are F32, K/V remain F16; no precision change, allocation,
host synchronization, extra mirror or CPU model forward. Its complete template
includes the same `f16_projection_body.inc`, binding only the two existing M/K
arguments to the actual caller constants. The native twelve-argument/160-byte
kernel ABI and dynamic row/tail handling stay unchanged. Input preparation
precedes either entry, and the same failure handler terminates a failed enqueue;
there is no native retry after accepting the candidate.

The private `LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC` build replaces
the numerical translation unit with one that includes the complete native TU
and adds the qualified variant. It never links duplicate native exports. The
option requires optimized gfx1151 and rejects conflicting private comparisons.
Both bench and server use this single executor/core/model archive. Within this
private build only, the process-static exact override
`LIE_DIAG_ATTENTION_FIXED_SURFACE=1` selects the eligible candidate; absent,
invalid and OFF values retain native. Normal builds contain neither the private
entry nor this environment branch. There is no new CLI or session switch.

R480 verifies the real linked caller, all six original C17 function bodies,
all 24 complete device functions and full metadata against the R479-qualified
image, eleven original public numerical host bodies, and 35 unchanged other
images. These are CPU/static build facts. R481 subsequently verifies actual
loaded-image selection and12calls perchunk on both arms,26frontiers and24full
128-ID vectors,148hashes and exact saved-review replay. Canonical same-binary
C1 AR/noMTP PP2048/chunk2048/TG128 through8K improves PP0.135917%; AR guard
-0.024029%has opposing paired signs and is not proven non-inferiority.
Original-F32 fidelity, task quality and HTTP serving remain separate gates.
The selected normal R467 build remains unchanged pending automatic normal
selection delivery. No new normal256K curve or operator-to-model extrapolation.
