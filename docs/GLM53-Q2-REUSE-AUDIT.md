<!-- SPDX-License-Identifier: MIT -->

Correction to the historical source inventory: matching generic MMQ bodies
is not reuse of Qwen Q2's main optimized expert prefill. That executor selects
compact paired IQ2 F16 WMMA and scaled Q2 down; GLM still uses separate generic
MMQs. Adapting the compound route to4096/2048 and the Flash clamp is required.
The bounded-grid fallback experiment passes components and one128-ID replay,
but does not establish full-request acceleration.
[Exact distinction and measurements](GLM53-ROUTED-PREFILL.md).

# GLM5.3-Flash reuse acceptance audit

Current evidence,2026-10-08: all16 full2048 component stages pass, and the
complete original-weight optimized graph executes2048→128 with observed4096
fit on the owner-reserved .155. The subsequent unchanged-binary ROCm trace
confirms788 prefill/810-per-step projection calls and identical128 output IDs.
It finds an unconnected decode optimization: the scalar DSA selector costs
61.403% of decode kernel time. The subsequent decode-only connection of the
existing parallel selector passes14 GPU cases and native sanitizer/lifetime
checks. One new identical-contract model trace gives33.923→13.687 seconds
decode and128 identical IDs; all1408 selections use the parallel path.
Full independent state/quality, cancellation/fault retirement, long-context
fit and canonical .157 performance remain open. The historical table below
retains preceding source/qualification observations; its older owner hold and
missing full-size geometry are superseded by these specific records.
[Complete runtime attribution and corrective order](GLM53-RUNTIME-ATTRIBUTION.md),
[measured decode correction](GLM53-DECODE-INDEX.md),
[full-size component coverage](GLM53-FULL-SHAPES.md),
[actual complete-model receipt](../config/glm53-optimized-model-functional-qualification.json).

This is the current requirement map for [GLM53-Q2-REUSE](GLM53-Q2-REUSE.md).
The goal remains incomplete. A source connection, an unchanged numerical file,
a host fixture or a prior vector result does not qualify the complete optimized
Flash graph. The source-aligned .155 MMQ trial and all eight remaining prepared
operator modes now pass, with independently verified closure under the owner's
existing functional authorization. Missing full-size geometries and complete-model
 gates remain unproven; every new scope needs fresh coordination/admission.
No performance-host access is inherited.

| Requirement | Authoritative current source/evidence | Current conclusion and remaining acceptance |
|---|---|---|
| Exclusive original antirez GLM5.3-Flash target | glm53.c, glm53_roles.def, captured original tensor catalog and reference-policy.json | Binder requires actual45 trunk/46 total, hidden4096,288/top8, KDA64×128, latent512/no RoPE and mixed stored formats. Ordinary GLM is outside scope. Original metadata/first response are saved; broad full-model quality is open. |
| Reuse matching Qwen quantized numerical bodies | qwen-quant-port.json, qwen-mmq-port.json; actual MMQ functional receipt | Selected15 vector and6 matrix files remain exact.31 actual matrix/group/head/live-map cases pass with full original-GPU output bytes. Sampled FP64 products depend on packed activations; untested full geometries, activation-quantizer and complete-model acceptance remain open. |
| C17 model/executor/state/resource ownership | session.c, prefill.inc, executor.c, batch_layout.c and private GPU C ABI | LIE owns graph, allocations, state and publication. HIP implements numerical bodies privately. No upstream executor/context/allocator or CPU model forward is introduced. |
| Genuine layer-wise prefill | prefill.inc and batch_graph host receipt | Blocks up to2048 execute all45 layers with shared causal state. No generic scalar matrix fallback occurs in the candidate. The last known token alone uses the vocabulary head. Actual optimized model execution remains unrun. |
| Shared activation preparation | paired Q/K, dense/shared/routed gate/up; qwen_mmq_wrapper.hip.inc | Matching projection families reuse one packing within an ordered group. Mixed families retain their own encoding. Tested grouped/ragged outputs match original GPU launches; missing full-size geometries and activation-quantizer quality remain open. |
| Complete projection identity/phase coverage | Existing batch_graph plus captured catalog offsets and projection inventory receipt |810 projection tensors including the head are checked against exact mapping/offset/extent/type/geometry and expected phase entry; grouped descriptors are expanded individually. Nine complete native sequences and six equal-shape role/layer-swap refusals pass. Production files/kernels/benchmark remain unchanged. Norm/convolution/state operators and deferred MTP/vision are outside this projection census. Complete-graph arithmetic, actual device-state/quality/fit/rates remain unqualified. |
| Vector/map lifetime isolation | qwen_quant_wrapper, exact-wrapper native guard receipt and actual MMQ GPU receipt | Four overlap checks reject all vector group views before writes, including late descriptors. Corrected320 native/sanitizer checks and the actual GPU live-map guard now pass. Disjoint work preserves the map; tested ticket/process retirement passes. Complete-graph GPU faults/cancellation/lifetimes remain unqualified. |
| Q8 DSA heads in both phases | qwen_heads MMQ prefill; decode_heads with original selected Q8 vector; existing --decode-heads-only fixture | Actual64-head K_B/V_B bindings use MMQ in PREFILL and the original vector in candidate DECODE. Existing scratch/identity channels retain head-major layout; no new numerical body or allocation. Focused native phase/failure/resource controls pass; eight actual GPU head cases pass full original packed/output bytes. New Q8_1 head activation quality, full-model state and complete-graph speed remain open. |
| Device expert maps and distinct down rows | Prefill routes begin/end and prepared ticket; decode.inc/decode_experts.hip.inc with original vectors; existing --decode-experts-only fixture | Prefill reuses one288-bank/top8 map; decode uses sanitized device IDs, shared gate/up packing and distinct down columns in existing scratch. Seven coupled original-vector comparisons include packing, ordered outputs and active-map refusal. Host lifetime/publication checks pass; all seven GPU cases pass original packing/ordered outputs, invalid-ID/sticky-fault and map refusal; complete-model state/retirement remains unqualified. |
| Routed MMQ launch policy | Original selected mmq_kernel.inc column-tile stride and qwen_mmq.hip.cpp launch | The full assignment grid handles arbitrary ragged/repeated-ID buckets. A smaller positive grid could still cover all tiles through the original non-CDNA stride; no distinct-ID assumption, map ABI change or new numerical body is needed. Upstream records no end-to-end gain from capping this grid on gfx1151. GLM has no measurement; the conservative policy remains intentional, not missing numerical reuse. |
| Flash router and expert epilogue | route_top8, swiglu_vector, experts_combine | Sigmoid/bias top8, lower-ID ties, original normalization/floor×2.5 and clamp10 remain explicit; eight slots and shared sum retain order. The complete routed path still needs quality/state evidence. |
| All direct non-MMQ PREFILL roles | BF16 grouping and direct_batch.hip.inc; exact C17 role checks | Actual BF16 mHC/indexer, Q8 K128 low-rank and F32 router use grouped original-format arithmetic in PREFILL. No new stored quantization or implicit activation narrowing there. All36 direct trials and16 BF16 projections pass original full GPU arrays; complete-model state/quality remains open. |
| Matching Q8 K128 decode | matrix exact F_B/G_B phase binding, typed vector width guards; existing --decode-lowrank-only fixture | Original Q8 vector/quantizer handles actual128→8192 without padding. Candidate DECODE makes68 calls; PREFILL/older controls retain their paths. Native phase/failure/resources pass; four GPU low-half scale/code/full-FP64 operator cases pass, with original one/four-row output bytes matching. Existing Q8_1 activation arithmetic now applies here; full state/model quality and speed remain unqualified. |
| mHC transfer with original arithmetic | hc_split_body.hip.inc, hc_batch.hip.inc and retained source audit | Original20-pass split, zero-initialized collapse, separate RMS and ordered expansion are retained. Eight fused/grouped GPU compositions pass full original arrays; full-model quality remains unqualified. |
| Genuine causal KDA | selected Flash KDA prefill port and query-association correction | One F32 convolution/recurrent frontier evolves over the suffix. Qwen GDN is not substituted. Nine whole/split/warm-state GPU cases pass full original bytes and independent recurrence; full64-head2048 geometry remains untested. |
| Flash DSA pool/cache/selector | dsa_batch, original dsa.hip.inc, index_scores_prefill, index_select_batch and DSA-state/score receipts | F16 latent/pool, F32 tail, pool4 and each query's causal frontier are retained. Prefill scores share keys while mapping the original128-lane tree onto32 lanes; scalar/decode is unchanged. Signed top512 ordering/non-finite behavior remain explicit. CPU address checks pass; all15 actual synthetic score/state/output/future-exclusion cases and19 selector cases pass; complete-model state remains unqualified. |
| Attention reuse without new precision | dsa_attention_batch.hip.inc and paired-attention source/compiler receipt | Two prefill heads share each latent load while retaining independent original F32 dot/softmax/output order. Decode/control is unchanged. Larger per-CTA LDS/register use is recorded. Original full arrays pass in the15 DSA state cases. No runtime gain or model acceptance is claimed. |
| Inference dependency and cancellation control | scoped actual C17 prefill/decode graphs, GPU complete/scope_end, pending logits/frontier publication; publication regression receipt | FIFO queues dependencies and drains before candidate publication. Decode removes intermediate route D2H. Prefill now matches its final cancellation check after finite/identity validation, correcting a native failing regression. Four final-boundary concurrent-cancel/identity cases preserve all outputs/frontiers and poison state. Host controls pass; actual GPU fault retirement, cancellation latency, C1 speed and concurrency gains remain distinct unqualified hypotheses. |
| Correct phase dispatch | step_phase/session_prefill; saved phase contract; mixed-phase shared-frontier host receipt | A one-token prefill tail remains prefill; Q2 four-row vector down is decode-only. Mixed calls retain34 KDA/11 DSA bindings across2048 and pool4 with exact committed/visible positions; all101 mock handles are distinct/fixed and context-full refusal is atomic. These host checks qualify no actual numerical state bytes. Speculative verification/MTP remain unsupported; GPU qualification of the new graph is open. |
| Bounded reusable resources | batch_layout.c, deferred_workspace_bytes, saved layout/resource receipts |44 workspace buffers total3018642180 bytes at2048/131072. Persistent state, host staging/registration and kernel LDS remain separate. Integer capacity through1M is not real fit or serving acceptance. |
| Existing canonical benchmark | ExistingBench.cmake, frozen333-file manifest, original2048 input and saved native receipt | No new benchmark tool or token/chunk/reference substitution. Latest measured partial graph remains PP8.885479445/TG3.775221353; the optimized batch graph has no new rate. Canonical performance follows permitted actual qualification. |
| Preserve model quality | original-weight answers and saved128-token continuations; prepared independent references | Matching a newer Q8 control is not no-degradation proof. Q8_1/Q8 matrix activation packing differs from F32. Independent full-model quality/state/continuation remains required before promotion. |
| Owner machines and persistent worktree | source branch/evidence and actual MMQ admission/release/strong closure | Persistent feature worktree; the MMQ and eight-mode .155 component scopes use prior owner authorization after source alignment and fresh four-peer/original-lease admission. Every child/runner/strong closure/controller0, all peers notified; current OWN ALL NONE. No .157/other-host/model access, service/tuning/cleanup or foreign resource mutation; no future grant. |

Source scope also remains distinct from the shared executor's other features.
GLM HTTP wiring, tool/constrained templates, prefix/state transfer, MTP, vision,
sampling beyond the admitted greedy path and multisequence serving are still
explicitly absent or deferred in the GLM provider. The general LIE server's
capabilities do not prove those GLM paths. They are not silently replaced with
a new benchmark tool or an ordinary GLM engine.

The next required evidence is missing full-size component geometry, persistent
complete-model GPU state and independent model acceptance after source alignment
and permitted coordinated admission. Prepared component comparisons now pass;
they do not substitute for these remaining gates.
[Actual eight-mode coverage and exact limits](GLM53-OPERATORS-GPU-QUALIFICATION.md).
Saved controls are retained, not rerun merely because a new source slice builds.
Any performance comparison uses the existing unchanged benchmark and recorded
input, timed scope, phase, cache history, sampling and concurrency.

The latest local source review resolves two stale roadmap statements: the
coupled decode comparison mode is already prepared, and a compact routed grid
is not a mandatory unimplemented correction. It does not promote the candidate
or lift the owner hold. Production sources, selected numerical files and the
existing benchmark are unchanged; no compiler, test or inference is executed.
[Exact local source review](../config/glm53-source-readiness-review.json).

Subsequent artifact review finds that the KDA fixture predates the current
GPU archive and is missing from the latest receipt. Its current C17 fixture
object compiles and offline relink passes; seven other artifacts remain exact.
The nine existing component modes now have a checked dispatch/case inventory
and current executable hashes. No production/numerical source changes, GPU test,
model access or admission occur. The manifest is local preparation only;
complete-model quality and canonical performance remain unproven.
[Current candidate preparation](GLM53-OPTIMIZED-VALIDATION.md).
