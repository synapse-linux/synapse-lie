<!-- SPDX-License-Identifier: MIT -->
# Complete original GDN prefill restoration

The selected native GDN prefill now contains the complete numerical body from
TensorFold v0.6.1, pin `17c73e189f5e6a5304cda7ea37f086f9c49b4788`, including
its register-stage `Prefetch` and 16-byte shared-memory alignment. The preceding
native port loaded each stage directly into shared memory. Source restoration
is complete. The fresh selected-native build and private operator GPU
qualification pass on dedicated `.158`. All24 complete original/native byte
pairs and123 archived members verify locally; independent collection postflight
passes. The new128K model-state/logit comparison is active. No new full-model or
performance result is accepted yet.

The [preparation receipt](benchmarks/2026-10-05/dgx-gdn-prefill/preparation.json)
binds local sources, source/dispatch counterexamples, syntax checks, focused
CTest/sanitizer results and immutable uploaded capsules. The preceding
[128K model proof](DGX-DEFERRED-FLOW.md) remains bound to its original source
and executable; it does not qualify this replacement.

## Source and execution contract

Only `kernels/cuda/gdn_prefill.cu` changes within the frozen 200-file model
runtime. Every numerical helper, BF16/F32 widening template, register-prefetch
stage, recurrence, explicit FMA and shuffle is copied from the complete original
body. Removing the guard template parameter and its immutable early-return
restores the original numerical body byte for byte. Existing C ABI wrappers,
launch predicates and compiler flags remain unchanged.

The selected C17 front produces F32 Q/K. The wrapper continues to instantiate
`chain_kernel<float, ROWS, 32, GUARDED>`, with ROWS128 when value heads are at
least the prepared SM count and ROWS64 otherwise. The full original BF16
template remains in the source but is not selected by this ABI. Compilation
retains `-O3 --fmad=false` and SM121. Existing front/back/tail orchestration,
allocation, state ownership, streams, event completion, guards and reactive
publication remain unchanged. No worker, host wait or metrics field is added
to the runtime.

The first-party [source checker](../tools/import-gdn-prefill-kernels.py)
verifies the original source identity, complete body after guard removal,
head/SM dispatch and contraction flags. Its write mode accepts only the recorded
preceding source SHA, preserving existing work on any other identity. Eight
changed-body/dispatch/identity/flag counterexamples are refused. This establishes
source fidelity, not original-weight inference or performance causality.

The imported numerical body retains Apache-2.0 provenance; the C wrappers and
qualification tools retain MIT. [Provenance](../third_party/tensorfold-gdn-prefill-v061-audit.json).
Other selected GDN IO/decode kernels retain their earlier recorded provenance.

## Completed private GPU qualification

`native-gdn-prefill-restore-r1`, capsule `1c4d8732a97940f1`, acquires the original
exclusive persistent lease device66306/inode35395086. It verifies the complete
849-file original import, preceding 437-file source/nine binaries and stopped
reference configuration before copying into a fresh persistent build. Exactly
one runtime file changes. The complete benchmark, graph and layer-guard binaries
are rebuilt; preceding qualified artifacts are not overwritten.

The completed private comparison uses original GPU `gdn_io.front`, `gdn.chain`
and `gdn_io.back` without changing their source. It covers both NK8/NV24 and
NK16/NV48, rows1/2/31/32/33/63/64/65/127/128/129/2048, nonzero initial recurrent/
convolution state and both represented RMS epsilon values:24 cases. All seven
readonly input spans and ten mutable output/scratch spans are serialized with
explicit byte lengths. Complete native output/state/scratch bytes must match
the unchanged original, with no tolerance or partial-vector comparison.

Each case passes ordinary, guard0, guard1, guard1 with truly uninitialized
unused input buffers, and ordinary/guard0/guard1 captured graphs replayed twice
from reset input. Ordinary, ASan/UBSan/LSan and all four CUDA sanitizer controls
each complete240 executions,4152 exact fields and4543835040 compared bytes.
All11 arms and the controller have their expected terminal exits: comparison
negative99, all others0. All CUDA error/hazard summaries are zero. A deliberately
changed expected output byte returns99 after cleanup. The separate synthetic
model graph and cross-layer guard arms are additional controls; they are not
original-weight model proof.

The prepared [collector](../tools/tensorfold-v061/collect-gdn-prefill.py) and
[local archive verifier](../tools/tensorfold-v061/verify-gdn-prefill-archive.py)
independently recheck complete packets/output bytes, actual terminal arm logs,
immutable source/binary bindings, original extension/compiler identities,
reference configuration and owned process retirement. Twelve synthetic corrupt
packet controls pass locally. Completed collection and its independent postflight
exit0, verify191/192 retired owned identities, preserved stopped-reference
configuration and GPU free. Every123 archive member and its866078234-byte
transport hash verify locally. Direct local packet parsing compares every24
complete raw output pair,559851648 bytes including both sides.
[Qualification receipt](benchmarks/2026-10-05/dgx-gdn-prefill/qualification.json).

The rebuilt441-file source contains200 runtime files; only `gdn_prefill.cu`
differs from the preceding source. Four fresh selected artifacts and two private
diagnostics are bound, alongside all nine preceding immutable artifacts. The
qualified benchmark includes the restored prefill; the HTTP service is untouched.
Top-level `numerical_qualified=false` remains intentional at complete-model scope;
`operator_numerical_qualified=true` records this narrower completed proof.

## Model and performance gates

Prepared capsule `f794ab895b78e8a1` contains separate model-state/logit and
uninstrumented performance controllers. Both require this candidate's completed
operator proof and exact selected source/binaries. The numerical campaign
`native-gdn-prefill-state-logits-r1` is now active under a freshly acquired
persistent lease. Its ASan/UBSan observer builds against the new real CUDA
archives with exit0; native/current-original GPU captures run serially.
The performance controller remains unlaunched until actual capture completion.
The numerical comparison preserves the established physical131072-token prompt,
capacity262144, chunk2048, int8 KV, C1, 256 AR outputs, seed1234 and drafts off.
It must compare548 equivalent-frontier fields and all256 complete BF16 logit
vectors/device token-status records. The last original pending recurrent row
remains explicitly excluded; this is not complete pending-owner acceptance.

Only then may the separate uninstrumented native/current-original performance
pair run with the same settings. Diagnostic observer waits and byte transfers
are excluded from performance controls. Preserving the original prefetch could
reduce a prefill cost; neither source equality nor a faster isolated kernel
would establish full-model gain. No reactive speedup, decode gain, DeepGEMM
benefit, MTP/vision result or complete conversion follows from this preparation.

The remaining original multi IO/windows, previous-accepted-row bank/sealing/
publication, attention multi/tree, batching/context growth/PLE read-ahead and
model graph selection still require their separate implementation and gates.

## Prepared model evidence transport

The [model collector](../tools/tensorfold-v061/collect-gdn-prefill-model.py),
capsule `8f5dcc75e572a95c`, is prepared/unlaunched while the model capture runs.
It first rechecks this candidate's complete actual operator
proof, selected source and four new artifacts, plus all nine preceding frozen
artifacts. It then verifies actual548 raw field pairs/full256 vocabulary
vectors and256 eight-byte device token/status records for the model campaign,
or independently recomputes PP/TG from the uninstrumented request intervals.
Separate native/original archives keep each transport below the existing4GiB
bound. Collection and independent postflight require a freshly acquired lease,
owned process retirement, stopped reference/full configuration and GPU free.

The unchanged shared raw/model validators are reused with the new qualification
binding; the existing28-arm qualification schema is not applied to the restored
kernel. Nine private CPU corruption fixtures pass with the new archive wrapper.
The archive verifier's transport-validation function AST is unchanged. These
checks qualify evidence preparation only, not the new model or performance.
[Preparation receipt](benchmarks/2026-10-05/dgx-gdn-prefill/model-collection-preparation.json).
