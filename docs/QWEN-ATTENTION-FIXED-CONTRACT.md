<!-- SPDX-License-Identifier: MIT -->
# Attention caller-surface qualification contract

## Private late-V staging model binding — R640

`lie_qwen_attention_view` is a borrowed C17 descriptor with one span validator;
its historical private typedef/entry aliases preserve the exact R639 ABI.
`lie_qwen_attention_wave_model_request` owns eligibility for ordinary 2048-row
sparse 24/2-head d256/ratio4 work in the existing late-V regime, with checked
scratch/context capacity and the measured 2048-word workspace. Both private
arms validate the same loans and query the same candidate module residency.
They enqueue exactly one retained native/private producer on the borrowed
stream; a failure is propagated without fallback after acceptance. There are
no new allocations, waits, session owners, external headers or metrics fields.
The shared executor's existing semantic signal excludes MTP/speculation/vision;
all earlier prefixes and other phases stay native. Five actual host contracts
and all three client links pass. Actual model launch/residency and PP/TG are
pending; R639's numerical/operator result does not qualify model throughput.
[Full tests and remaining gates](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-WAVE-MODEL-PREPARATION-R640.md).

## Accepted fixed projection caller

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

Normal optimized gfx1151 builds use one numerical TU that includes the native
projection in full and adds the qualified entry. The shared C17 predicate
selects it automatically for the exact ordinary2048-row caller. Unsupported
rows/phases keep the native enqueue; unsupported targets keep the original TU.
There is no normal environment override, allocation or new session/CLI switch.
Both bench and server use the same executor/core/model archive.

The private `LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC` comparison
compiles out automatic selection and retains only its process-static exact
`LIE_DIAG_ATTENTION_FIXED_SURFACE=1` override. Absent/invalid/OFF keep native.
It requires optimized gfx1151 and rejects conflicting private comparisons.
Neither composition links duplicate native exports. R482 tests normal,
diagnostic and native enqueues independently; the old fixture's ambiguous
bare CMake mode literal is fixed and its initial failed result is preserved.

R480 verifies the real linked caller, all six original C17 function bodies,
all 24 complete device functions and full metadata against the R479-qualified
image, eleven original public numerical host bodies, and 35 unchanged other
images. These are CPU/static build facts. R481 subsequently verifies actual
loaded-image selection and12calls perchunk on both arms,26frontiers and24full
128-ID vectors,148hashes and exact saved-review replay. Canonical same-binary
C1 AR/noMTP PP2048/chunk2048/TG128 through8K improves PP0.135917%; AR guard
-0.024029%has opposing paired signs and is not proven non-inferiority.
Original-F32 fidelity, task quality and HTTP serving remain separate gates.
At R481,the selected R467 build was retained pending the automatic normal
delivery below. No operator-to-model extrapolation follows from that stage.

R482 builds normal bench/server/captured with that automatic selection and no
compiled diagnostic key. All24complete GPU bodies/metadata,12numerical host
bodies and the C17 archive remain exact to the R481-qualified family. Normal
runtime/throughput verification subsequently passes in R483:all8cases,148hashes,
26frontiers/24full outputs,exact saved review and external retirement. R482 is
selected. Normal PP+0.010259%is mixed (2K/6Kmeans slightly negative),with no
all-cell non-inferiority claim. AR guard+0.073790%does not prove an AR kernel
gain. Earlier same-binary/operator gains are retained;R467stays as reference.
This does not claim a fresh normal256K or HTTP qualification.
