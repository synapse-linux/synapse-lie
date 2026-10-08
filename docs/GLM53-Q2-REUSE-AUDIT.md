<!-- SPDX-License-Identifier: MIT -->

Current routed-down shape trial: a Kyojin-inspired 64-token tile lowers
original-format Q2 down kernel time9.3% at the unchanged original16K point,
but two complete prefills are slower. Both new128-ID continuations equal the
immediate parent. The active 48-tile source/binary is restored; the patch and
all actual exits remain preserved. This is not a promoted Q2 optimization or
an independent quality result. [Full evidence](GLM53-ROUTED-DOWN64.md).

Latest sparse audit: prefill beyond2048 now connects a two-pass latent WMMA
composition using selected Qwen helpers and unchanged GLM selection/state.
Four actual GPU cases pass, including128K operator frontier, full2048 geometry,
split continuation and a coupled state comparison. Complete DSA component
0.950936→0.412190s is diagnostic; original-model16K is prepared but unrun.
DECODE/short-tail entries remain separate. Independent quality/state,
long-context model fit and .157 performance gates remain open.
[Current phase policy and exact evidence](GLM53-SPARSE-PREFILL.md).

Latest attention audit: Qwen causal WMMA now handles the eligible dense
prefill window, with original Q8 K/V expanded through the selected half-weight
GEMM. Actual trace counts replace 22 head-MMQs and11 latent attention calls
with 22 expansion GEMMs and11 dense attention calls. PP12.054312→8.007072s
on the unchanged .155 input; four new GPU cases pass. Output first differs
at token105, and cold setup makes the complete job slower. Sparse attention,
independent quality/state/long-context and canonical .157 acceptance remain
open. [Current comparison and resource contract](GLM53-DENSE-MHA.md).

Latest dense-path audit: all 417 rank-two Q8 prefill projections now use
Qwen F16/I8 WMMA at the actual Flash shapes, with only22 per-head Q8 MMQs and
one final vocabulary vector remaining. GPU trace counts and native exact
weight bindings verify the connection. Eight new operator cases pass;
complete .155 PP improves12.468642→12.054312s, but the output diverges at
token18 and no independent quality/.157 acceptance follows. DSA attention,
KDA, wide BF16/router matrices and fused/dedicated decode remain open.
[Current measurements and evidence](GLM53-DENSE-Q8.md).

Correction to the historical source inventory: matching generic MMQ bodies
is not reuse of Qwen Q2's main optimized expert prefill. That executor selects
compact paired IQ2 F16 WMMA and scaled Q2 down. GLM now connects that compound
route at4096/2048 with its original clamp in the default-OFF prefill candidate.
Actual42+42 expert launches replace84+42 generic MMQs in the complete model.
Prefill is12.468642s versus19.605964s parent and16.669541s earlier control on
the same instrumented .155 contract. Five fused GPU arrays match separate
projections, but478 high-amplitude FP64 threshold failures remain and the
original-model continuation changes at token0. Independent quality is open.
Decode still needs Qwen's fused gate/up route.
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
existing functional authorization. The new compact path is separately exercised
at full GLM geometry with the limits above; complete-model acceptance remains
unproven. Every new scope needs fresh automatic coordination/admission.
No performance-host access is inherited.

| Requirement | Authoritative current source/evidence | Current conclusion and remaining acceptance |
|---|---|---|
| Exclusive original antirez GLM5.3-Flash target | glm53.c, glm53_roles.def, captured original tensor catalog and reference-policy.json | Binder requires actual45 trunk/46 total, hidden4096,288/top8, KDA64×128, latent512/no RoPE and mixed stored formats. Ordinary GLM is outside scope. Original metadata/first response are saved; broad full-model quality is open. |
| Reuse matching Qwen quantized numerical bodies | qwen-quant-port.json, qwen-mmq-port.json, qwen-routed-port.json and component/model receipts | Original15 vector/6 matrix files remain exact; four selected compact-path files and the documented GLM adaptation are added. Actual fast IQ2/Q2 dispatch is confirmed in the model. The new numerical cohort is partial, not all-pass; activation and full-model quality remain open. |
| C17 model/executor/state/resource ownership | session.c, prefill.inc, executor.c, batch_layout.c and private GPU C ABI | LIE owns graph, allocations, state and publication. HIP implements numerical bodies privately. No upstream executor/context/allocator or CPU model forward is introduced. |
| Genuine layer-wise prefill | prefill.inc, batch_graph and compact model trace | Blocks up to2048 execute all45 layers with shared causal state. Actual2048 original-model execution is saved. Last-token vocabulary head and one-token prefill phase semantics remain intact; long-context/state qualification remains open. |
| Shared activation preparation | paired Q/K, dense/shared gate/up and compact routed IQ2/Q2 | Dense/shared families retain one ordered packing per group. Compact experts use one F16 input and scaled down rows, reusing the shared-UP allocation after consumption. Tested synthetic fusion bytes match; independent high-amplitude and full-model quality limits remain. |
| Complete projection identity/phase coverage | Existing batch_graph, captured catalog and compact trace | All810 projection roles remain individually checked. Compact prefill uses42 paired expert groups,788 logical projections in746 projection kernels at2048 (causally inactive indexer roles excluded); decode810 per step remains unchanged. Release/native ASan/UBSan/LSan graph/lifetime/contract3/3 pass. This does not establish device-state or quality equivalence. |
| Vector/map lifetime isolation | qwen_quant_wrapper, exact-wrapper native guard receipt and actual MMQ GPU receipt | Four overlap checks reject all vector group views before writes, including late descriptors. Corrected320 native/sanitizer checks and the actual GPU live-map guard now pass. Disjoint work preserves the map; tested ticket/process retirement passes. Complete-graph GPU faults/cancellation/lifetimes remain unqualified. |
| Q8 DSA heads in both phases | qwen_heads MMQ prefill; decode_heads with original selected Q8 vector; existing --decode-heads-only fixture | Actual64-head K_B/V_B bindings use MMQ in PREFILL and the original vector in candidate DECODE. Existing scratch/identity channels retain head-major layout; no new numerical body or allocation. Focused native phase/failure/resource controls pass; eight actual GPU head cases pass full original packed/output bytes. New Q8_1 head activation quality, full-model state and complete-graph speed remain open. |
| Device expert maps and distinct down rows | Prefill routes begin/end and prepared ticket; decode.inc/decode_experts.hip.inc with original vectors; existing --decode-experts-only fixture | Prefill reuses one288-bank/top8 map; decode uses sanitized device IDs, shared gate/up packing and distinct down columns in existing scratch. Seven coupled original-vector comparisons include packing, ordered outputs and active-map refusal. Host lifetime/publication checks pass; all seven GPU cases pass original packing/ordered outputs, invalid-ID/sticky-fault and map refusal; complete-model state/retirement remains unqualified. |
| Routed MMQ launch policy | qwen_mmq.hip.cpp fallback, qwen_routed.hip.cpp fast prefill | The bounded cap4 generic path passes six original-output comparisons but does not improve the complete request. Compact paired-IQ2/scaled-Q2 now handles experts in the candidate prefill graph; the generic numerical entry remains a separately retained fallback/control. |
| Flash router and expert epilogue | route_top8, swiglu_vector, experts_combine | Sigmoid/bias top8, lower-ID ties, original normalization/floor×2.5 and clamp10 remain explicit; eight slots and shared sum retain order. The complete routed path still needs quality/state evidence. |
| All direct non-MMQ PREFILL roles | BF16 grouping and direct_batch.hip.inc; exact C17 role checks | Actual BF16 mHC/indexer, Q8 K128 low-rank and F32 router use grouped original-format arithmetic in PREFILL. No new stored quantization or implicit activation narrowing there. All36 direct trials and16 BF16 projections pass original full GPU arrays; complete-model state/quality remains open. |
| Matching Q8 K128 decode | matrix exact F_B/G_B phase binding, typed vector width guards; existing --decode-lowrank-only fixture | Original Q8 vector/quantizer handles actual128→8192 without padding. Candidate DECODE makes68 calls; PREFILL/older controls retain their paths. Native phase/failure/resources pass; four GPU low-half scale/code/full-FP64 operator cases pass, with original one/four-row output bytes matching. Existing Q8_1 activation arithmetic now applies here; full state/model quality and speed remain unqualified. |
| mHC transfer with original arithmetic | hc_split_body.hip.inc, hc_batch.hip.inc and retained source audit | Original20-pass split, zero-initialized collapse, separate RMS and ordered expansion are retained. Eight fused/grouped GPU compositions pass full original arrays; full-model quality remains unqualified. |
| Genuine causal KDA | selected Flash KDA prefill port and full-shape receipt | One F32 convolution/recurrent frontier evolves over the suffix. Qwen GDN is not substituted. Nine whole/split/warm-state cases and actual64-head2048 operator geometry pass; independent whole-model state remains open. |
| Flash DSA pool/cache/selector | dsa_batch, original scoring, shared-key prefill scoring and parallel selector | F16 latent/pool, F32 tail, pool4 and causal frontiers are retained. Parallel selection is now actually connected to decode;14 added cases and128 original-model IDs pass. Original scoring remains. Broader GPU state/fault/quality remains open. |
| Attention reuse without new precision | dsa_attention_batch.hip.inc and paired-attention source/compiler receipt | Two prefill heads share each latent load while retaining independent original F32 dot/softmax/output order. Decode/control is unchanged. Larger per-CTA LDS/register use is recorded. Original full arrays pass in the15 DSA state cases. No runtime gain or model acceptance is claimed. |
| Inference dependency and cancellation control | scoped actual C17 prefill/decode graphs, GPU complete/scope_end, pending logits/frontier publication; publication regression receipt | FIFO queues dependencies and drains before candidate publication. Decode removes intermediate route D2H. Prefill now matches its final cancellation check after finite/identity validation, correcting a native failing regression. Four final-boundary concurrent-cancel/identity cases preserve all outputs/frontiers and poison state. Host controls pass; actual GPU fault retirement, cancellation latency, C1 speed and concurrency gains remain distinct unqualified hypotheses. |
| Correct phase dispatch | step_phase/session_prefill; saved phase contract; mixed-phase shared-frontier host receipt | A one-token prefill tail remains prefill; Q2 four-row vector down is decode-only. Mixed calls retain34 KDA/11 DSA bindings across2048 and pool4 with exact committed/visible positions; all101 mock handles are distinct/fixed and context-full refusal is atomic. These host checks qualify no actual numerical state bytes. Speculative verification/MTP remain unsupported; GPU qualification of the new graph is open. |
| Bounded reusable resources | batch_layout.c, deferred_workspace_bytes, saved layout/resource receipts |44 workspace buffers total3018642180 bytes at2048/131072. Persistent state, host staging/registration and kernel LDS remain separate. Integer capacity through1M is not real fit or serving acceptance. |
| Existing canonical benchmark | ExistingBench.cmake, frozen333-file manifest, original2048 input and saved native receipt | No new benchmark tool or token/chunk/reference substitution. Latest measured partial graph remains PP8.885479445/TG3.775221353; the optimized batch graph has no new rate. Canonical performance follows permitted actual qualification. |
| Preserve model quality | original-weight answers, saved continuations and compact FP64/GPU comparisons | Q8 packing and the new F16/scaled path change arithmetic. All new compact model tokens are saved; the first differs.478 unique completed high-amplitude threshold exceedances remain without relaxation. Exact fusion or readable text is not no-degradation proof; candidate remains opt-in. |
| Owner machines and persistent worktree | persistent feature branch and fresh .155 plans/releases | Owner-reserved .155 uses notifications only and automatic fresh source/model/boot/global-KFD/original-lease guards. Three compact operator runs exit1 with preserved causes; new model/runner/analysis0. All scopes close with independent retirement/hash/lease checks and all4 notices. No current own GPU window or other-host grant. |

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
