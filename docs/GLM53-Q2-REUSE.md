<!-- SPDX-License-Identifier: MIT -->

Current owner priority: Kyojin is now the primary reference for applicable
GLM optimizations; retain useful owned Qwen paths and original antirez formats.
The native chunk KDA experiment is connected only to PREFILL>=512. Matched16K
prefill rises188.539→197.706 diagnostic token/s, while the complete request
worsens and output diverges after12 IDs. The option remains default OFF.
Wide BF16/router execution and the remaining KDA preparation are next.
[Implemented bodies, exact comparison and limits](GLM53-KDA-CHUNK.md).

Latest DECODE update: the actual mHC BF16 projection now spreads24 waves
over24 blocks and batches loads without changing lane arithmetic. All128
original-model16K output IDs match the sparse parent; the instrumented .155
trace gives188.539 PP /9.686 TG tokens/s and106.146s complete job. Its11520
new mHC calls cost0.545908s, with none in PREFILL. The standalone mapped
component is byte-exact and falls15.739→4.883ms. No .157 result is claimed;
At that checkpoint Kyojin chunk KDA and wide BF16/F32 were unimplemented;
the newer KDA experiment is documented above.
[Complete comparison and attribution limits](GLM53-HC-DECODE.md).

Latest sparse update: the C17 PREFILL graph now composes Qwen WMMA primitives
for latent QK/statistics and PV beyond2048. Four GPU cases and native sanitizers
pass; a new T2048/position16K synthetic DSA comparison gives0.951→0.412s,
with exact state/selection and no output threshold exceedance. DECODE and
short tails keep their kernels. The matched original-model16K .155 diagnostic
now gives PP117.840→178.200 tokens/s (+51.222%), with TG9.446→5.624 tokens/s.
The latter includes four long dispatches of unproven cause; no times are
removed. Actual sparse dispatch is verified on all seven later2048 chunks.
Unprofiled .157 performance and independent quality remain open.
[Complete table and source evidence](GLM53-SPARSE-PREFILL.md).

Latest attention update: the initial dense Flash window now reuses owned Qwen
WMMA and half-weight projection bodies. Actual original-model prefill improves
169.898→255.774 diagnostic tokens/s (+50.546%) on the same .155 2048→128 input.
Four new GPU cases and focused native sanitizers pass; sparse attention,
decode fusion and wide BF16/F32/KDA work remain. The complete job is slower
because observed setup time rises, and output drifts after105 matching IDs;
independent quality and canonical .157 performance remain unqualified.
[Complete before/after and precise scope](GLM53-DENSE-MHA.md).

The owner's additional Kyojin reference is now pinned and reviewed. Dense
MHA versus sparse latent dispatch, native HIP chunk64 KDA and wide dense
execution address the largest measured gaps. Owned Qwen numerical reuse
was the initial priority; the newer owner instruction above prioritizes Kyojin
for applicable Flash mechanisms without replacing
the engine or original antirez formats. [Source map and next bounded work](GLM53-KYOJIN-AUDIT.md).

Latest dense update,2026-10-08: the actual GLM graph now uses Qwen's F16/I8
WMMA dispatch for all 417 rank-two Q8 projections, including K128. Eight new
operator cases pass; the same .155 model contract gives PP12.054312s versus
12.468642s compact parent, equivalent169.898 versus164.252 tokens/s. Q8
kernel time falls54.484%; other costs, slower complete job and token18 output
drift remain visible. Independent quality and .157 performance remain open.
DSA/KDA and wide BF16/router execution remain major gaps.
[Full current comparison and limits](GLM53-DENSE-Q8.md).

Current update,2026-10-08: the compact paired-IQ2/scaled-Q2 main prefill route is
now connected and traced at original GLM dimensions. Its .155 prefill is12.468642s
against19.605964s immediate parent and16.669541s earlier control under the same
2048→128 instrumented contract. This supersedes the generic-MMQ-only inventory
below. Synthetic threshold failures and token0 model divergence remain; independent
quality and canonical performance are open. Decode gate/up fusion is still missing.
[Current source, complete comparison and numerical limits](GLM53-ROUTED-PREFILL.md).
# Reuse existing kernels for GLM5.3-Flash

**Original reuse work: Qwen's working optimized numerical paths.**
The complete optimized graph's latest correction connects the existing Gufo
parallel selector to DECODE, retaining the original score arithmetic. New GPU
full-byte comparisons pass; an identical-contract .155 model trace falls
33.923→13.687 seconds for128 decode steps with identical output IDs. This closes
the measured dispatch omission, while independent quality/state/long-context
and canonical .157 performance remain open.
[Actual correction and remaining costs](GLM53-DECODE-INDEX.md).

Original-weight GLM generation and its first native benchmark now complete.
The sequential scalar implementation is a functional baseline; the owner
explicitly rejects treating it as fulfillment of the requested Qwen reuse.
Qwen results are not GLM results. No GPU reservation follows from this review.

## Owner correction: partial reuse must not occupy the performance host

The owner requires implementation alignment before further GLM GPU trials.
The last .157 head-only diagnostic remains closed. After source alignment, the
owner's existing .155 functional authorization supports a bounded component
comparison:31 MMQ cases and all eight remaining prepared modes now pass.
Every window is independently closed; the eight new modes take39.334653 seconds
without original weights or a benchmark.
The agent's prior ALL-host hold exceeded the conditional owner instruction;
it does not add a new approval requirement. No GLM lease, job, reservation or
future grant remains. Saved rates still describe their exact partial graph,
not the newly connected optimized integration.
[Retained MMQ evidence](GLM53-MMQ-GPU-QUALIFICATION.md),
[actual remaining operator coverage and limits](GLM53-OPERATORS-GPU-QUALIFICATION.md).

| Required coverage | Current implementation | Work before another performance trial |
|---|---|---|
| Reuse LIE/Qwen's matching quantized numerical paths | BATCH_PREFILL schedules dense/routed and Q8 per-head MMQ; matching gate/up and Q/K share packed input;31 actual GPU comparisons pass | Qualify remaining geometries/paths and complete-model activation/state/quality impact |
| Efficient prefill | Candidate evaluates blocks up to2048 tokens layer-wise; BF16 mHC/indexer reuse grouped weights, mHC fusion/vector reuse and Gufo partial top512 selection are wired | Qualify actual arithmetic, causal selection and persistent state |
| Routed expert execution | Prefill prepares device maps once per MoE layer; decode reuses original vectors over device IDs with shared gate/up preparation, distinct down rows and ordered sums | Qualify prefill maps and coupled decode grids/outputs/faults; unchanged scalar control remains separate |
| Inference scheduling | Default path completes each wrapper; optional token and whole-block scopes queue the actual C17 adapted graph in FIFO dependency order | Qualify actual GPU dependencies/retirement; preserve completed public results and cancellation/error draining |
| Flash-specific gaps, ordered references | KDA is not Qwen GDN; direct mHC and Q8 K128/F32 router adapt Qwen grouping with the owned F32 tree; mHC fusion and ordered top512 adapt Gufo/DeepSeek | Qualify the actual adapted operators and Flash state; kyuz0 remains only for recorded preceding-level gaps |
| Preserve model quality | Original stored formats remain unchanged, but Q8_1 activation arithmetic differs from F32 and the128-token continuation differs | Keep the candidate opt-in; matching the newer control is not no-degradation acceptance |

[Layer-wise candidate and host evidence](GLM53-BATCH-PREFILL.md).
No GPU/model/rate acceptance follows from this source integration.
[Current requirement-by-requirement acceptance audit](GLM53-Q2-REUSE-AUDIT.md).

The current candidate artifact preparation now includes the KDA fixture,
which predated the GPU archive and was not bound by the latest receipt.
Its C17 fixture rebuild/offline relink succeeds; other binaries and all
production/numerical sources are unchanged. Nine existing new-only comparison
modes are pinned and subsequently pass their actual .155 comparisons. Their
component scope does not establish complete-model acceptance or speed.
[Validation inventory and limits](GLM53-OPTIMIZED-VALIDATION.md).

The existing native graph now checks exact captured tensor identity and
phase-specific dispatch for all810 projection roles. Nine complete sequences
and six equal-shape role/layer-swap refusals pass;35 production model files,
selected numerical kernels and the frozen benchmark remain unchanged.
This closes host binding coverage, without qualifying arithmetic or model rates.
[Complete projection inventory and limits](GLM53-PROJECTION-COVERAGE.md).

The vector wrapper's map-lifetime audit found missing active-map overlap checks.
Input/scratch/output/weight aliases now refuse before zero IDs/packing/output;
disjoint FIFO work remains valid. The exact old host wrapper fails its new
regression;320 native checks and sanitizers pass after correction. Selected
numerical bodies, phase/resource contracts and benchmark sources are unchanged.
[Map validation correction and actual limits](GLM53-VECTOR-MAP-LIFETIME.md).

The final publication review fixes a C17 prefill cancellation gap: its last
acquire check now follows finite logits and file identity validation. Four native
cases cover concurrent cancellation and identity failure at that boundary in
decode and2048/2048/3 prefill. The old prefill case fails before correction;
focused candidate/default and native sanitizers2/2 pass afterward. All logits/
frontier sentinels and poison/refusal controls pass without GPU/model arithmetic.
The optimized numerical graph and canonical benchmark are unchanged.
[Regression and host-only qualification](../config/glm53-publication-qualification.json).
The existing graph fixture now retains persistent references between public
prefill/decode calls. A mixed sequence crosses2048, resumes a one-token prefill,
carries pool4 state and verifies context-full refusal. All101 KDA/DSA mock
handles are distinct/fixed with exact committed/visible positions and no new
allocation. Focused candidate/default and native sanitizers1/1 pass.
Production and benchmark sources are unchanged; actual numerical state,
whole-model quality and performance still require GPU qualification.
[Shared-frontier host-only receipt](../config/glm53-phase-state-qualification.json).

The remaining scalar-style DSA attention now has a source-level load-reuse
adaptation: each prefill CTA evaluates two query heads over the same selected
F16 latent rows. It retains the original per-head512-term F32 dot,256-lane
maximum/denominator trees and selected-slot output order. No query/probability
narrowing, online softmax, sink, RoPE or cache repacking is introduced.
This follows the owned Qwen head-pair mechanism and Gufo DeepSeek shared-KV
head groups; their full numerical kernels do not match Flash arithmetic.
The original scalar attention remains unchanged for decode/control. The
candidate doubles per-CTA LDS and raises register use, so source reuse is
not a speedup claim. The existing full-state GPU comparison now also prepares
mixed finite/invalid head pairs. The final15-case DSA state cohort passes full
original GPU state/output bytes; complete-model quality and speed remain open.
[Exact source, offline compiler and remaining acceptance](../config/glm53-attention-pairs-qualification.json).

The prefill index score candidate shares each original F16 pooled key across
eight independent waves instead of repeating128 key reads for each of32 heads.
It maps the original descending128-lane tree onto each32-lane wave, preserving
rounded F32 products and ascending weighted-head accumulation. Qwen's cached-key
mechanism is reviewed first; its four-head FMA tree differs. Gufo DeepSeek's
per-wave head scheduling informs this adaptation, while its64-head/float4 and
WMMA equations also differ. No upstream numerical body or precision change
is imported. Source CTA barriers change288→2; static LDS512→640,
VGPR9→18 and SGPR22→52 with zero private bytes are not runtime gains.
The scalar score/control is unchanged. The existing fixture adds non-finite
index queries/weights; all15 full-state cases now pass original GPU state,
score/output and causal future-exclusion comparisons.
Saved unchanged native host checks are hash-verified and reused.
[Source, compiler observations and open gates](../config/glm53-index-scores-qualification.json).

Decode now also reuses the selected original Qwen vectors directly over device
expert IDs. Eight IQ2 gate/up channels share one packed input; eight Q2 down
columns have distinct inputs and retain the decode-only four-row body.
The existing router/clamp/ordered sums,44-buffer plan and phase contract remain.
C17 drains and checks sticky faults and finite owned staging before publication.
Focused candidate/default and native sanitizer2/2 pass; nine compiler kernel
bodies/resources match the original numerical module. Coupled synthetic GPU
comparisons now pass; complete-model state/quality and performance remain open. The existing numerical
fixture now prepares seven coupled decode cases against original launches,
including packed bytes and refusal-before-mutation/fault behavior. Candidate/
default strict builds pass; all seven GPU cases subsequently pass. No host
remains occupied by this scope.
[Exact implementation and remaining acceptance](GLM53-DECODE-EXPERTS.md).

Candidate DECODE now also connects both Q8 DSA head projections to the original
selected Qwen vector body. C17 binds actual256→512/512→256/64-head roles;
distinct head inputs are packed once per projection, with identity channels
inside existing FIFO scratch and no allocation/map replacement. Prefill and
scalar controls retain their dispatch. Native head-failure/phase/resource checks
pass; eight actual-shape GPU comparisons now pass original packed/output bytes.
Extending
Q8_1 activation packing here is not arithmetic-neutral relative to F32 heads;
full-model no-degradation and complete-graph speed remain open.
[Decode head reuse and exact limits](GLM53-DECODE-HEADS.md).

Candidate DECODE now also reuses Qwen's original Q8 vector for actual
F_B/G_B128→8192 roles. Its32-value blocks and original quantizer already handle
K128; the host K256-only guards were unnecessarily restrictive. Exact C17
binding, typed width checks and natural output/scratch alignment precede launch.
PREFILL retains direct F32 grouping. Native phase/68-call/failure controls pass;
four independent operator cases now pass full FP64 dots and original one/four-row
output bytes. Q8_1 activation
quality and full-model state/performance remain open.
[Low-rank reuse and precise limits](GLM53-DECODE-LOWRANK.md).

The Q8_0 K_B/V_B projections in all11 DSA layers now reuse the same selected
Qwen dense matrix arithmetic with head-channel strides. Actual weights remain
[64,M,K], inputs [token,64,K] and outputs [token,64,M]; no transpose, fake
top64 routing, per-head host loop or additional workspace is introduced.
The original quantizer uses a512-value grid stride per channel, so K256 is
explicitly padded to512 with zero activation reads by that same kernel. One bounded
final guard follows upstream. This replaces22 scalar projection dispatches
per block at source level; it does not establish a measured gain.
Host/native sanitizer7/7 pass. Actual prepared MMQ head cases pass original GPU
bytes; full model-state and quality acceptance remain open. [Exact host-only receipt](../config/glm53-heads-mmq-qualification.json).

The subsequent BF16/mHC slice retains direct BF16 weights and normalized F32
activations. Four-token grouping reuses weights with the owned +32 FMA tree;
it includes actual BF16 DSA indexer roles, not only mHC. Gufo-inspired
split/collapse fusion and vector expansion retain the owned20-pass split,
zero-initialized sum, coefficient order and separate RMS. The existing GPU
original-body comparison now passes eight compositions and16 BF16 projections.
An initial narrow
BF16 dispatch failed the host graph and was corrected against the catalog;
all failures remain recorded. Final host/native sanitizer7/7 pass.
[BF16/mHC source and qualification](../config/glm53-hc-batch-qualification.json).

The prefill top512 slice now uses Gufo/DeepSeek signed score/index keys,
prefix-compressed radix boundary selection and a bounded1024-key final sort.
Qwen's non-negative mask selector cannot directly preserve Flash's signed
scores and score-descending selected-ID order. Every query restricts visibility
to position+t+1; four original IDs per pool and the current tail retain their
order. Non-finite rows retain the original strict-comparison scalar semantics.
Original score/scalar decode/attention source is byte-identical to3cfa6a1e.
Register keys cover32768 pools; larger contexts stream the same key mechanism
without additional global workspace. The original conservative routed grid is
retained: its examined capped alternative established no Q2 gain and no GLM
gain is inferred. Host/default/native sanitizer8/8 pass; the existing19-case
GPU selector comparison now passes original selected IDs/scores.
[Selector source receipt](../config/glm53-index-selector-port.json),
[host qualification and retained compilation failures](../config/glm53-index-selector-qualification.json).

The two KDA128→8192 Q8_0 low-rank roles and F32 4096→288 router now share
original decoded weights across four tokens. C17 binds only those exact
remaining roles; no scalar matrix fallback is allowed in the candidate graph.
The grouped FMA/warp-reduction body matches the already-owned BF16 grouping,
with only stored type and row stride substituted. Qwen SmallGemm's dot4 tree
is different; its F16 WMMA router requires F16 weights/inputs. The selected
MMQ Q8 loader reads eight blocks/K256, while a stored K128 row has only four.
These alternatives cannot be substituted as arithmetic-neutral direct reuse.
The new path adds no weight padding/repacking, activation narrowing or scratch.
Original scalar controls, quantized MMQ bodies and model/state layouts are unchanged.
Host/default/native sanitizer8/8 pass; the existing numerical GPU fixture's
new-only original-body comparison now passes all36 trials through2048 tokens.
[Direct grouping qualification and reference review](../config/glm53-direct-batch-qualification.json).

The existing numerical fixture now prepares --mmq-only comparisons for all
four matrix formats, prepared groups, stable device maps and head-channel
strides. Full original-launch output bytes, inactive IDs and ticket retirement
are covered, including actual288-bank/top8 and64-head Flash shapes. Sampled
FP64 dots use the actual packed activations and preserve affine minimum/sum
and half-product rounding; they are not an independent activation-quantizer
or model oracle. Private wrappers now refuse unaligned F32 output views before
packing. The synthetic reference's host238 checks pass; all31 prepared GPU
matrix/group/head/live-map cases subsequently pass and are retained without replay.
[Matrix comparison scope and host evidence](../config/glm53-mmq-numeric-qualification.json).

The Flash DSA pool/tail review preserves original numerical bodies, including
F16 latent/pool state and score-descending selected IDs. Independent CPU
address/assignment checks cover completed groups, every residual position,
whole/split suffixes and future exclusion through1M planned capacity; they
perform no attention or model forward. The existing DSA GPU fixture prepares
full state/output byte comparisons and future-row perturbations. The expanded
15-case cohort now passes, including2048-token and128K-frontier shapes.
Natural alignment of all15 typed buffers is checked before state mutation.
The first-party F16 fixture helper is corrected at subnormal/Inf/NaN boundaries;
production conversions and existing GPU operator bodies are unchanged.
Focused candidate/default CTest1/1 and native ASan/UBSan/LSan1/1 pass locally.
No new upstream code or benchmark is added; complete-model state/quality/fit/
rates remain unqualified. [Source review and precise limits](../config/glm53-dsa-state-qualification.json).

These are source observations, not a GPU bottleneck profile or predicted token
rate. Qwen's optimized dimensions/epilogues cannot simply replace Flash values:
hidden4096/expertFF2048/top8/288/clamp10 and BF16/F16/F32 state contracts must
remain explicit. Generic batching can transfer without importing the whole
executor or changing weights. No new performance run is justified merely by
renaming the vector loop or adding callbacks.

The first corrective source slice at006fb3b8 compiles the actual Qwen tiled matrix
bodies for IQ2_XXS/Q2_K/Q4_K/Q8_0, their format-specific packed activations and
the three-pass stable expert maps. LIE_GLM53_QWEN_MMQ=ON compiles only this
numerical candidate; that checkpoint still uses its recorded vector path. C17 owns
the bounded workspace for2048 tokens/288 banks/top8, and the private GPU wrapper
validates sizes, owners and aliases before any launch. No global pool, scratch
growth or upstream executor is copied. A routed gate/up input is shared across
slots; down input is distinct per slot. Maps and prepared scratch remain alive
until completed consumption. The generic safe grid still spans every assignment;
The conservative grid remains intentional in the current integrated graph:
the selected non-CDNA numerical body already supports column-tile grid strides,
but its recorded capped-grid experiment established no Q2 gain. Reducing the
launch grid is an unqualified GLM performance hypothesis, not missing Qwen
arithmetic or a required correction before component qualification.
[Exact Qwen numerical subset](../config/glm53-qwen-mmq-port.json).

The recorded KDA gap now has three Flash-prefill numerical kernels from
kyuz0 pin4738e702: preparation, recurrence and output. Persistent conv/recurrent
state remains F32 and shared across the causal suffix; Q/K/V/gate preparation
scratch is explicitly mutable. The copied decode kernel is unchanged; a suffix
must not be dispatched as independent decode rows. All buffers/aliases validate
before mutation, and the caller owns completion/frontier publication.
[Flash-only port and reference order](../config/glm53-kda-prefill-port.json).

Release matrix compilation and focused host layout/lifetime/ABI3/3 pass, as do
native ASan/UBSan/LSan3/3 with leak detection and no suppressions. The host
layout fixture executes477 checks without weights or a numerical forward.
No new GPU/model run occurred. Full numerical/state parity, the layer-wise
C17 prefill graph, DSA/mHC batched operations, Flash-clamped expert epilogues,
original-model quality and performance are still required. These ports are
progress toward that implementation, not its acceptance.
[Host commands and scope](../config/glm53-mmq-host-qualification.json).

## Owner-required reference order and exclusive target

1. **LIE with Qwen:** start from retained, qualified first-party changes and
   numerical paths already used by the owned Qwen branch. Reuse the kernel
   bodies for compatible quantizations before designing a generic replacement.
2. **Gufo:** inspect its independently fetched pinned source, including the
   antirez DeepSeek V4 Flash port. Its mHC, MoE, indexer and attention kernels
   are the next references when LIE/Qwen does not cover an operation.
3. **kyuz0/ds4, `main-gfx1151`:** use the specifically requested Strix Halo
   GLM5.3-Flash implementation for remaining gaps. The read-only audit pins
   revision `4738e702dbb1eeba2a3296b9bbd153e586a76f70`.

The exclusive target is **GLM5.3-Flash**, original antirez mixed-format weights.
The ordinary/full GLM model is outside implementation, reference and benchmark
scope. A shared filename or `glm` function prefix is insufficient: a fallback
must be traceable to the Flash variant and match its actual equations, geometry
and state precision. Record the missing coverage at preceding levels before
selecting a lower-priority reference. Historical provenance remains accurate;
it is not an instruction to keep using a superseded reference preference.

The kyuz0 pin explicitly declares `DS4_SHAPE_GLM53.name = "GLM 5.3 Flash"`
and `DS4_VARIANT_GLM53`: 46 total layers/45 trunk, hidden4096,288 experts/top8,
expert width2048, KDA64×128 and no-RoPE latent KV512. Its Flash graph calls
`ds4_gpu_glm53_kda_prefill` and the Flash-specific pooled indexer. These source
checks identify the intended variant; they are not GPU or performance evidence.
[Reference policy and source hashes](../config/glm53-reference-policy.json).

## Direct kernel reuse now prepared

The original IQ2_XXS, Q2_K and Q8_0 block formats match. Their Qwen numerical
kernels can be copied directly, retaining packed integer dot products, codebooks
and scale arithmetic. GLM dimensions, expert strides and model epilogues must be
bound separately. Copying the entire Qwen executor is unnecessary.

The first bounded numerical port retains the original Qwen Q8_1 activation
quantizer, generic MMVQ projection and retained LIE-Q2 four-row projection body
byte-for-byte, with the existing dependency headers. Every selected upstream file
matches the owned qualified Q2 source manifest. The subset is 204637 bytes,
not another model/runtime checkout. Its private launch ABI accepts plain pointers
and scalars; LIE owns scratch, stream, resources and completion. The copied
one-row kernel is its control; four rows test the retained grouping mechanism.
GLM's unchanged original rank3 banks are selected by the checked LIE wrapper.

The explicit `LIE_GLM53_QWEN_PROJECTIONS=ON` candidate is now wired to GLM's
C17 matrix dispatch, with shared prepared gate/up inputs and session-owned
scratch. The default graph remains the recorded control. It retains Qwen's
Q8_1 activation conversion, which differs from the current scalar F32 graph;
original weights alone do not establish numerical parity. No uncapped Qwen
gated epilogue is instantiated. GLM clamp10 and router rules remain in the owned
graph. Compilation/host fixtures are separate from numerical, original-model
quality and end-to-end speed qualification. The new synthetic .155 GPU checks
pass759 comparisons, including grouped/separate and one/four-row byte equality;
maximum independent absolute error5.40167e-7. This is not model quality or speed
qualification. [Graph integration and evidence](GLM53-QWEN-PROJECTIONS.md).

The first three-format candidate now also answers the retained original24-token
2+2 prompt correctly on .155 and reaches a genuine stop (eight generated tokens,
GPU/supervisor0, release d119a122 and independently verified closure). Its text
differs from the earlier13-token F32 control. This is one functional result,
not broad quality, logit parity or .157 performance evidence.
[Original-answer receipt](../config/glm53-qwen-answer-qualification.json).

The next source slice instantiates Q4_K already present in the selected Qwen
closure for the actual68 Flash KDA Q/K weights, with paired prepared input.
It also adds explicit prefill/decode dispatch: one-row control remains prefill
even for its final one-token tail; Q2 routed down uses four rows only in decode.
Host lifetime/ABI and unsuppressed ASan/UBSan/LSan checks pass2/2 for this
phase contract. The actual Q2 down2048→4096/Q4 KDA4096→8192 GPU suite passes
36981 new-only checks, max independent error2.49129e-6, with one/four-row and
grouped/separate outputs byte-exact. The extended original-model short response
now matches the saved control text and13-token length, with a genuine stop.
The unchanged .157 PP2048/TG128 sample observes8.47124/3.76620 tokens/s versus
saved3.63560/2.34963 (+133.008%/+60.289%). Full128-token continuations differ,
so broad quality/no-degradation remains open; the control is not rerun.
[Measured candidate](../config/glm53-qwen-native2048-qualification.json).
No normal GLM or additional stored weight format is added.

The next owned C17 slice reuses LIE/Qwen's last-`n_logits` contract: known
prefill tokens execute every causal trunk/state update, while vocabulary-head
work and logit download occur only at the last token of each submitted suffix.
Host lifetime/ABI and unsuppressed ASan/UBSan/LSan pass2/2. Original .155
prompt/response/13-token stop also matches the saved short control; full
logit/state parity and broad quality remain unqualified. The unchanged .157
sample now measures PP8.88548/TG3.77522, observing +4.890% PP over the saved
Qwen-path control; all128 output IDs match that control. The0.239% TG variation
does not establish a decode gain. [New-only benchmark receipt](../config/glm53-prefill-head-native2048-qualification.json).
The measured7db7422a binary predates this slice. Genuine batched prefill and reduction of completed per-operator
waits remain larger next opportunities. Reactive lifetime control alone does
not establish their numerical speedup.

Source receipt: [selected kernels](../config/glm53-qwen-quant-port.json).
Prepare with `python tools/prepare-glm53-qwen-kernels.py QWEN-SOURCE`, or verify
an existing materialization with the same tool's `--verify` option.

## Operators that cannot be substituted by a Qwen kernel

| GLM5.3-Flash operation | Adaptation required | Reference selection in owner order |
|---|---|---|
| KDA recurrence and batched prefill | Qwen GDN has different update/gating equations. Common quantized projections remain reusable. | Retained LIE/Qwen and Gufo snapshot have no KDA implementation; use kyuz0's Flash-only `ds4_gpu_glm53_kda_prefill` after that gap check. Historical decode port already exists. |
| MLA/DSA latent attention | Flash consumes F16 latent KV512 and indexed positions, with no RoPE tail. | Start with LIE attention/projection primitives, then Gufo DeepSeek latent/selected-attention mechanisms; use kyuz0 Flash calls where geometry, precision or causal semantics remain uncovered. |
| Flash indexer and pooled cache | Pool4, normalization/APE, selected pools and current tail retain Flash rules. | LIE selector tuning, then Gufo `ds4_rocm_indexer_score.hip.hpp`/`ds4_rocm_indexer_topk.hip.hpp`; kyuz0 Flash pooling/expansion/batch scoring only for remaining Flash-specific semantics. Do not substitute DeepSeek FP4/Hadamard encoding. |
| Direct mHC and Sinkhorn | Flash BF16 16384→24 mixing differs from Qwen low-rank HC; four-stream split/collapse can transfer separately. | Gufo DeepSeek `hc4_split_one`, `hc_split_weighted_sum_fused_kernel`, `hc_split_weighted_sum_norm_fused_kernel` and expansion kernels are the next numerical sources before kyuz0. |
| Router and bounded routed SwiGLU | Flash sigmoid/bias selection, top8/288, scale2.5 and clamp10 are model rules. | LIE/Qwen projection cores first; Gufo DeepSeek clamped gate/up and MoE helpers next. Adapt the epilogue, not the quantized format. |

These areas need Flash-aware adaptation. Gufo already contains candidates for
fused mHC/Sinkhorn, clamped MoE and bounded top-k; they must be evaluated before
requesting another implementation. Additional sources are useful only after a
specific uncovered operation is identified at all three ordered levels.

The candidates below follow this order. Their Qwen results motivate transfer
tests but do not establish GLM5.3-Flash speedups.

## First transfer candidates

| Priority | Existing mechanism | GLM adaptation and acceptance |
|---|---|---|
|1|Reuse prepared activations and scratch across adjacent projections; pair shared Q8 gate/up|GLM uses4096→2048 shared experts, not2560→640. Reuse only the same activation encoding and completed lifetime; Q8_K and Q8_1 are different. Keep private scratch where routed and shared consumers overlap.|
|2|Phase-specific dispatch and isolated compilation|Prefill tails remain prefill even at one token. Decode and speculative verification have distinct qualification. Keep compiler changes isolated from already qualified functions.|
|3|Q2 down input reuse across four output rows|Port the grouping mechanism to2048→4096/top8/288. The current production entry is hardcoded640 logical/768 physical→2560/top10/512 and cannot be reused literally.|
|4|Prefill routing by expert, shared tile metadata and existing intermediate buffer reuse|Use GLM's actual tile occupancy and288 experts. Scaled F16 intermediates from Qwen remain an arithmetic change requiring separate GLM quality checks, even with unchanged GGUF weights.|
|5|IQ2 gate/up codebook in2KiB LDS; coalesced compressed reads|The Q2 component passed906 exact output comparisons, but the subsequent model run demonstrated no throughput gain. Keep a GLM-specific hypothesis for4096 input/2048 output/top8, with original sign/scale/reduction behavior and GLM's routed SwiGLU clamp.|

The retained Qwen down grouping improved complete component latency6.96%; its
unchanged original128K model trial observed a small decode gain. These facts
motivate a candidate, not an inherited GLM throughput claim. The IQ2 LDS
component timings were variable. Its new original130925-token/eight-decode
model run completes on .157 and reports1338.152114 PP/26.087829 TG versus
saved1337.972303/26.101627: +0.013439% PP and−0.052859% TG. The Q2 thread
reports all four replies identical and releases at18:08:03UTC. Raw result,
command exit0 and release hash0d852d5f are read locally without rerunning or
modifying the Q2 worktree. This single observation demonstrates no model
speedup; it is not sustained TG128 or independent task-quality qualification.
LDS remains a lower-priority GLM hypothesis, not a promoted Q2 optimization.
[New evidence reference](../config/glm53-q2-reuse-observation.json).
Source/result references:
[down grouping](Q2-DECODE-DOWN-ROWS.md), [IQ2 LDS](Q2-IQ2-DECODE-LDS.md),
[phase dispatch](Q2-PHASE-DISPATCH.md).

## Concrete arithmetic differences

`experiments/q2-iq2-decode-lds.inc` fuses uncapped
`(g * sigmoid(g)) * u`. The GLM metadata specifies clamp10; the pinned reference
clamps the routed gate from above and up to both bounds before multiplication.
Retaining codebook staging while copying that uncapped epilogue would change
GLM behavior. Model-specific routing also uses normalized top8 weights×2.5.

The retained Qwen executor's optimized IQ2 prefill dispatch explicitly requires
hidden2560, expert width640 and stored down width768. The scalar four-row down
entry additionally hardcodes10 slots and512 experts. GLM's corresponding
dimensions are4096,2048 (no640→768 padding),8 slots and288 experts.
The original expert triplet occupies7077888 compressed bytes per GLM expert;
weight storage and activation precision must be accounted independently.

The shared-Q8 path's input lifetime techniques are transferable. Its particular
F16 epilogue and scaled routed intermediates must not be silently promoted as
quality-neutral. Reuse a prepared input only until its producer overwrites it;
pointer equality alone is not a sufficient cache identity. All scratch/weight
slot reuse must follow completed device work, including cancellation paths.
Reactive scheduling provides lifetime/admission control; it does not itself
establish faster numerical execution.

## Historical Flash numerical port provenance

The already-used independent antirez source atb1b4ea03 contains, in
`rocm/ds4_rocm_glm.cuh`:

- `ds4_gpu_glm53_kda_decode` and `ds4_gpu_glm53_kda_prefill`, plus operator
  fixtures in `tests/test_glm53_kda.c`.
- `ds4_gpu_matmul_q4_K_tensor` for the existing dense KDA Q/K weights.
- `ds4_gpu_glm53_indexer_pool_update_tensor`, pool selection expansion and
  GLM-specific batched scoring.
- Low-rank QK/value projections and indexed latent attention paths, including
  causal batched and split decode implementations.

This records the origin of existing code/evidence; it does not supersede the
owner's new LIE→Gufo→kyuz0 selection order. Generic `glm` numerical routines
are candidates only when the Flash call graph proves their relevance. Preserve
LIE's C17 executor, state ownership and scheduling.

Availability of these routines does not prove their performance or complete
dependency closure in LIE. Establish the arithmetic reference per operator,
then apply Qwen's applicable data reuse and launch techniques; request another
reference only when an actual uncovered semantic or kernel dependency appears.

## Avoid repeating unproductive Q2 experiments

Compressed expert slots remain useful if residency requires streaming, but the
Q2 experiment did not improve throughput over full residency. Do not enable
USB expert streaming as a presumed optimization. Likewise, the Q8/SSM BK4 and
wave-balance experiments passed numerical checks but regressed their measured
components; they are not default transfer candidates. The Qwen low-rank HC
scalar fusion is a different operation from GLM mHC.

## Machine split

The owner now permits .155 for functional/correctness tests, with the original
model on the mounted USB drive:
`/run/media/paperboy/models/models/gguf/antirez/glm-5.3-flash-gguf/GLM-5.3-Flash-Q2.gguf`.
This workspace runs on .155; use local execution, not SSH to itself. The native
C17 catalog command exits0 with unchanged before/after model identity. The
9515198-byte catalog SHA-256 matches the saved .157 catalog exactly. No tensor
payload was read or hashed; complete-model payload identity remains unverified.

Keep performance benchmarks on .157 with their bound model/input/build/power
conditions. USB load times and .155 kernel timings are not .157 performance
evidence. GPU work on either host still requires its own fresh coordination.
The existing `run-glm53-cpu-checks.py` remains the frozen .157 r1 recipe;
its boot/lease identity must not be repointed by replacing only the model path.
[Target identities and evidence](../config/glm53-test-targets.json).
