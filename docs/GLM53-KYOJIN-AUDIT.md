<!-- SPDX-License-Identifier: MIT -->
# Kyojin review for original-weight GLM5.3-Flash

The later [matrix/IQ2 comparison](GLM53-MATRIX-IQ2-REOPENED.md) measures
261.577→371.247 prefill tok/s at 16K and 264.387→330.537 at 128K on `.157`.
It combines the reopened BF16/router matrix paths with the native Kyojin
wave-pipeline idea adapted to original IQ2 weights. Decode is unchanged
within these samples; task quality remains open. The chronological source
screens below retain their original results and are not profiles of this
new candidate. The [next two-tile design](GLM53-IQ2-WAVE-PIPELINE.md)
documents the remaining addressing/epilogue changes and resource costs.

The next original-format expert import adapts LIE/Qwen's F16 Q2 down-output
storage and direct ordered combine. It is default OFF because the new
rounding boundary can change model logits. The masked build preserves IQ2
code and Q2 register counts, while GLM quality/rate work stays in the final
grouped integration gate. [Exact source scope](GLM53-Q2-HALF-OUTPUT.md).

The source-only sparse-PV follow-up now packs two adjacent F16 probabilities
into one aligned LDS store in LIE's existing two-pass HIP path. The masked
gfx1151 screen changes the PV body but not QK or resource allocation;
numerical and model tests remain grouped at the end of import work.
[Exact scope](GLM53-PV-PACKED-PROBS.md).

## Transfer the algorithm, adapt the weight reader

The original antirez GGUF representation constrains the load/decode portion
of a numerical kernel, not its scheduling algorithm. An EXL3 kernel cannot
read IQ2_XXS or Q2_K bytes unchanged, but its grouping, shape selection,
tiling, staging, fusion and batch policy can be implemented around LIE's
original-format decoder. This distinction governs the next trials:

| Kyojin idea | Current LIE position | Next original-weight question |
|---|---|---|
| Group assignments by expert and reuse a weight tile across rows | Already connected in `qwen_routed.hip.cpp`, with 16-row bucket padding and paired gate/up IQ2 | Can a better task-to-CTA mapping reduce empty slots and short-tile work without a host count readback or worse occupancy? |
| Choose GEMM work by actual shape | Original-I8 Q8 BK4 candidate compiles without spills; the older screen counted 96 wide K16384/M4096 calls, while the later R2 trace counts 88 calls and 0.979 s | Screen the **routed IQ2/Q2** shape policy before a complete-model wide-Q8 test; keep PREFILL and DECODE choices separate. |
| Overlap weight fetch/decode with matrix work | Routed IQ2/Q2 already fetch one stage ahead; its per-block codebook, sign and affine decode still run inside the hot K loop | A [compact raw-prefetch import](GLM53-IQ2-COMPACT-PREFETCH.md) moves IQ2 expansion to LDS commit and lowers the active paired BN64 body from 102 to 96 VGPR without spill. The later grouped lossless-import arm is exact at 16K and measures +0.839% prefill in one `.157` sample, but also changes sparse PV; the IQ2-only contribution is unmeasured. The narrower [scale-reuse candidate](GLM53-IQ2-SCALE-REUSE.md) has a smaller estimated ceiling. |
| Avoid redundant sparse-value movement | Two-pass QK/PV is connected; PV has 16-byte value loads but scatters eight scalar halves per load into transposed LDS | Test a different value-layout/transpose body only if the gfx1151 code object proves less work without spills; preserve selected-key order and F32 accumulation. |
| Larger prefill chunks | Kyojin documents a 4096-token big-chunk policy; LIE's C17 batch and routed plan currently cap a chunk at 2048 | Treat 4096 as a separate end-to-end graph/state experiment after the kernel bottlenecks; a planner-only edit would not be valid. |

The pinned Kyojin decode path can fold its FP16 `g_b` low-rank projection
into gated normalization. That path is reached through `_kda_dec_cat`, whose
eligibility checks require contiguous FP16 projection weights and small
decode batches. LIE already folds the KDA output RMS normalization and
sigmoid into its decode recurrence kernel, but its original antirez `G_B`
projection is Q8_0 and is still computed separately. Moving `G_B` into the
recurrence would require the same Q8 input quantization, integer dot and
rounding as LIE's current matrix path; simply copying Kyojin's FP16 fusion
would change both representation and arithmetic. This is a separate
numerical and decode-performance candidate after the indexer quality gate.
[Kyojin decode gate dispatch](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/gated_delta_net.py#L1152),
[LIE fused KDA epilogue](../src/models/glm53/kda_kernel.hip.inc).

Kyojin also groups its decode `g_a`, `f_a` and `beta` low-rank projections
behind one shared-input path. LIE now has an opt-in original-Q8 adaptation:
one Q8_1 activation pack serves three Q8_0 matvecs inside one validated scope,
with an extra 128-float temporary for the live `g_a` result. It saves two
activation-pack/ID-clear launches, but does not fuse the three weight kernels.
The matched 16K TG observation is10.003 tok/s ON vs10.120 OFF, inside the
observed control spread and not a demonstrated gain. Keep it OFF in both the generic build and current candidate composition;
reassess only if final integrated evidence gives a reason to restore it. [Source and raw comparison](GLM53-KYOJIN-PORT-ROADMAP.md#kyojin-kda-decode-input-projection-grouping).

The saved 16K trace charges 10.525 s to paired IQ2, 7.543 s to Q2 down,
and 8.056 s to sparse PV out of 62.902 s of prefill GPU kernel time. These
are stage costs, not recoverable savings. The older complete mixed Q8 grid
bucket containing the wide-shape candidate is 2.548 s and includes other
shapes; its 4.05% fraction was a loose upper bound. The later R2 trace pairs
quantizer and GEMM dispatches and isolates the actual wide shape at 0.979 s,
with 88 calls.
[Original trace](../evidence/glm53-index-wmma-bound-model16k-155-r2/glm53-index-wmma-bound-model16k-r2-trace_kernel_stats.csv),
[older wide-shape count](../evidence/glm53-q8-wide-i8-bk4-local-r1/shape-bound.json),
[R2 shape pairing](../config/glm53-expert-q8-shape-audit.json).
An additional source-led [paired expert SwiGLU candidate](GLM53-ROUTED-FAST-SWIGLU.md)
adapted Kyojin's fast sigmoid exponential to the original IQ2 path. It
removed 221 static BN64 instructions, but an original-weight .157 comparison
changed the first greedy token 785→7984 for only +0.228% one-shot prefill.
The variant remains OFF with task quality unassessed and no repeatable speedup.
The [quality audit](GLM53-QUALITY-AUDIT.md) withdraws the earlier rejection
based only on this greedy divergence.
At that earlier checkpoint, the strongest measured Kyojin-style candidate was the default-OFF
[input-scaled index WMMA scorer](GLM53-INDEX-WMMA-BOUND.md): a fresh matched
`.157` 16K run measures 258.441→268.623 prefill tokens/s (+3.94%), with all
129 original-weight F32 frontiers byte-identical. This single pair does not
prove repeatability or quality at longer contexts. The later grouped
[lossless-import trial](GLM53-IQ2-COMPACT-PREFETCH.md) includes the routed-IQ2
raw prefetch and packed PV stores. It passed the `.155` full-F32 16K witness
and measured only a small combined +0.839% prefill in one `.157` sample.
Head64 PV adds +4.732% versus that arm in the same window. This does not
isolate IQ2 or prove repeatability; the next high-context diagnostic should
time routed experts, PV and the growing index stage separately before another
register-only IQ2 trial. Any later GPU run requires a fresh coordinated
admission.

A first task-mapping trial caps the resident expert worker grid at 384 and
lets each CTA consume additional compact tasks at grid stride. It retains
the original GGUF reader and requires no host count readback. Matched
gfx1151 compilation leaves the default kernel assembly unchanged, but the
candidate raises the actual paired IQ2 BN64 register count 102→121 and
Q2 down BN48 96→133 VGPR. Neither spills, yet the larger register demand
could reduce occupancy enough to erase savings from skipped empty CTAs.
This implementation is rejected before GPU use and the active source is
restored; the source patch, both successful code objects and the initial
HIP macro error remain local [static evidence](../evidence/glm53-expert-grid-stride-local-r1/static.json).
The failure narrows the next dispatcher design: keep the compact task list,
but avoid extending the entire numerical K loop's register live range across
multiple tasks in one CTA.

The newest transfer tests Kyojin's per-shape GEMM policy on the original Q8
K16384/M4096 attention-output projection by selecting LIE's existing F16
WMMA body. The first .157 numerical arm has 42/136 FP64 tolerance flags;
the unchanged-input original-model comparison was not started. The option
remains default OFF pending a corrected fixture run and measured same-host
PP/TG/quality comparison. [Exact trial and closure](GLM53-Q8-WIDE-F16.md).
The mechanism in the pinned `hgemm.cu` is specifically a per-shape ROCm
solution search and cached selection for dense F16 GEMM, with decode-sized
matrices excluded. Its published 20–35% kernel gain cannot be assigned to
LIE's Q8 kernel. Shape-sensitive selection and an explicit performance gate
are transferable without changing the stored GGUF weights; a future
original-I8 tile variant should be screened against the same model shape and
arithmetic before any conversion or cached F16 mirror is considered.
An offline original-I8 screen rejects a 256-row tile because it spills36
VGPR/lane; a four-K-block stage retains zero spills but needs twice the LDS.
It is default OFF pending same-host original-model results.
[Code-object comparison](GLM53-Q8-WIDE-I8-BK4.md).

The proposed PV denominator reuse now has a bounded original-format test.
It removes three quarters of the compiled full-division sequences but leaves
steady PV call time unchanged; one long call contaminates the complete model
run and generated IDs diverge at token20. The candidate is rejected and the
parent restored. [Static, numerical and model evidence](GLM53-PV-RECIPROCAL.md).

The follow-up original-weight count probe shows that the compact expert
dispatcher launched substantial empty work. A tighter exact C17 bound reduces
the paired IQ2 grid611→539 and Q2 grid719→623 at the2048-token chunk. IQ2
kernel sum falls11.207–11.523→10.550s at16K, but whole prefill remains
inside the saved control interval. The actual lists still average424/505
tasks, so a format-preserving persistent dispatcher is a distinct hypothesis;
no Kyojin EXL3 decoder is adopted. Source review corrects a tempting but
false attribution: the existing `live_tok_tiles` branch already skips WMMA
for complete empty tail tiles. Their activation staging still writes zeros,
and a default-OFF [LDS-tail candidate](GLM53-ROUTED-PADDED-ACT.md) omits those
writes with unchanged compiled register/spill footprint. Its numerical and
runtime effects remain untested.
[Proof and complete observation](GLM53-ROUTED-CAPACITY.md).

The matrix-shaped DSA indexer transfer remains default OFF. A follow-up
original-F32 refinement restores all2048 synthetic top-k orders and all128
original-model output IDs, but its16K complete prefill is225.027t/s versus
238.569–255.230 saved scalar controls. The score stage itself falls from
about5s to2.340s including both selections; unrelated long kernel calls
appear in the same run. This is no whole-prefill win or certified numerical
bound. [Source and measured limits](GLM53-INDEX-WMMA.md).

Kyojin's grouped expert prefill sorts assignments by expert and reuses one
weight read across up to16 rows. LIE already groups expert assignments in
`qwen_routed.hip.cpp` and tiles its original GGUF IQ2/Q2 kernels over those
rows. Repeating that grouping alone would duplicate existing work. A better
task mapping or stage schedule can still be adapted to the GGUF decoder;
the remaining large transfer needs a concrete reduction inside the current
IQ2/Q2 body or the sparse-PV value transpose.

The saved 16K trace narrows the IQ2/Q2 question. The original-format paired
IQ2 kernel takes 11.523 s over 336 calls, with 104 VGPR per lane and a
`32 × 611` CTA grid per call; scaled Q2 down takes 6.671 s over 336 calls,
with 96 VGPR and `32 × 719` CTAs. `compact_bounds` constructs packed tasks on
the device, but both launch capacities are host-side worst-case bounds and
unused task slots return early. The trace gives the launched count, not the
actual populated task count, so it cannot attribute those seconds to idle
CTAs. A bounded next diagnostic should record the actual pair/down task
counts and then compare the cost of the current launch against a persistent
or compact task dispatcher on the same original-format kernel. This is a
larger potential target than another sub-second KDA launch fusion, with no
speedup claimed before a matched original-model measurement.

The first query-row tile transfer is now measured against LIE's current
indexer. Four queries share a key without changing F32 score arithmetic, and
both test shapes match bit for bit; the original16K-shaped kernel is 8.62%
slower. Kyojin's speed-relevant mechanism is the matrix dot over F16 query
and key tiles, which this F32-preserving scalar trial did not transfer. The
candidate was rejected and the active source restored. Further indexer work
must address matrix arithmetic and score/top-k quality together; reactive
scheduling is outside this path. [Exact trial](GLM53-INDEX-QUERY4.md).

The block-16 KDA triangular-solve transfer is now measured. It lowers the
isolated inverse6.2× at64 heads/2048 tokens, but one original16K run has no
established complete-prefill gain and first differs from the saved parent at
generated token19. The patch is retained and active source/binary restored.
The next larger unported Kyojin mechanism is the GEMM-shaped indexer score
tile; its F16 query/score contract needs an original-F32 adaptation before
another model trial. [Exact comparison](GLM53-KDA-BLOCK16.md).

A follow-up transfer from the owned Qwen attention path tried staging the
next selected value tile before sparse PV WMMA. The code object had no spill
and all numerical cases passed, but the original16K PV sum rose to10.022s
and complete prefill had no gain. The patch is retained as a negative trial;
active source/binary are restored. This confirms that the dense fused
attention prefetch cannot be adopted on source analogy alone in a separate
PV pass. [Full matched observations](GLM53-PV-PREFETCH.md).

The latest code-led transfer vectorizes the existing sparse QK F16 tile
loads/stores. Compiled gfx1151 assembly confirms three 16-byte loads instead
of 24 scalar half loads per lane/D64. Four numerical cases and two identical
original16K model observations pass; QK falls8.17–8.32→3.89/3.12s, while
whole prefill improves once and regresses once. It is retained as a kernel
optimization, with no whole-model or decode claim. Reactive work is outside
this transfer. [Source, code-object and full timing review](GLM53-QK-VECTOR.md).

The next source review narrows the remaining transfers. Kyojin's two-pass PV
already matches LIE's principal algorithm: 16-key tiles, stored QK scores,
one final max/sum and F32 WMMA accumulation. LIE already uses 16-byte global
value loads; its transpose into LDS and output accumulator account for the
next code-object question. Kyojin's output-column split was measured here
and made PV slower. Kyojin's `TRIM` skips trailing invalid selections, but
LIE's indexer fills 2048 entries and adds at most three tail IDs, so it
cannot remove most of the 16K PV work. A further PV edit requires a concrete
instruction/traffic reduction in the existing value transpose or fragment
load before another model trial. The reference is Kyojin's
[`_dsa_lat2p_pv_kernel`](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/attention_fn/dsa_triton.py#L462)
and LIE's `latent_pv` in `src/models/glm53/qwen_latent_prefill.hip.cpp`.

KDA has a distinct unported mechanism: LIE's diagonal `intra` and serial
64-row `inverse` cost 1.50 and 1.41 s on the saved query-pack r2 prefill,
whereas Kyojin's
[`kda_chunk_intra.py`](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/vendor/fla/kda_chunk_intra.py)
uses 16-row blocked triangular solves and matrix products. This is a
credible numerical port only after matching LIE's gate/accumulation contract;
even eliminating the entire 1.41 s inverse would save at most about 2.1% of
the 67.18 s measured prefill. It cannot alone close the external throughput
gap. Kyojin's EXL3 expert kernels still cannot read original antirez IQ2/Q2
blocks, so their throughput cannot be assigned to LIE's 17.26 s routed
expert sum without a format-preserving kernel design.

## Current transfer decisions at the original 16K point

The retained paired-Q8 and output-split trials close two more Kyojin-style
ideas without replacing the current positive sparse-query candidate. The
following numbers are kernel sums from the saved active
[query-pack r2 trace](../config/glm53-latent-query-pack-model16k-r2-attribution.json),
not promises of recoverable wall time.

| Area | Current kernel time | Kyojin mechanism and LIE decision |
|---|---:|---|
| Sparse QK + PV | Saved parent 8.322 + 8.094 s | Two-pass WMMA connected; QK 16-byte load transfer lowers QK to 3.118–3.892 s but whole PP is mixed. Output-column split reduces registers but makes PV slower and is retained only as a patch. Next: code-led PV memory work with exact selected-key arithmetic. |
| Original IQ2/Q2 routed experts | 10.493 + 6.771 s | EXL3 kernels cannot read antirez blocks. Existing owned Qwen/Gufo-derived compact kernels remain; a wider Q2 down tile improves that kernel but worsens both whole prefills. |
| KDA | 6.615 s | Native chunk recurrence is connected, but complete-model quality remains open. Intra and triangular inverse alone cost about 2.9 s; optimize those before a new micro-fusion with a 0.17 s gate-prefix upper bound. |
| DSA index score | 5.029 s | Four-row grouping passes exact synthetic checks but has no completed model rate; its register footprint rises sharply. Redesign resource use before another original-model trial. |
| KDA small input consumers | Q8 input pack 0.657 s across all stages | Pairing F_A/G_A removes272 pack calls and about0.049 s, but two full prefills regress; it remains a patch. |
| Wide BF16/F32 projections | 1.644 + 0.738 s | Original-format WMMA ports are connected for PREFILL and improve its time; independent full-model quality still gates promotion. |
| MTP decode | separate | Kyojin's published speculative rates require GLM draft state and acceptance logic, not a numerical kernel transplant. |

This keeps Kyojin first for GLM-specific algorithms, while preserving the
original antirez format and measured LIE phase policy. The next substantial
numerical transfer is KDA intra/inverse preparation or a lower-register DSA
score tile. Neither inherits Kyojin's EXL3 quality or speed from source alone.

The small KDA input-consumer idea now has a bounded original-Q8 test:
pairing `F_A`/`G_A` removes272 quantizer launches per16K run, but both
complete prefills are slower than the saved parent. The active graph and
binary are restored exactly. [Two model traces and limits](GLM53-KDA-FA-GA-PAIR.md).

The optional sparse-PV output-column split is now tested with the original
antirez model. It reduces per-CTA VGPR/LDS use and passes all four numerical
cases, but PV kernel time rises 8.094→8.227 seconds and complete prefill is
slower in a cold/setup-affected run. The active positive query-pack kernel is
restored exactly. [Matched trial and limits](GLM53-SPARSE-PV-SPLIT2.md).

The follow-up DSA index-score grouping trial preserves original F32 scoring
and passes15 exact synthetic state cases, but its original16K run is
incomplete after more than six minutes. Code-object VGPR use rises18→69;
an unrun LDS alternative still uses52. Both patches and the stopped run are
retained, while the active positive sparse-query build is restored exactly.
No throughput or quality gain is claimed for scoring.
[Trial and limitations](GLM53-INDEX-SCORE-GROUP4.md).

The next sparse-attention transfer reuses a scaled F16 query across QK key
tiles. A first-party packing kernel plus a C17 scratch extension produce
two complete original16K prefill gains,238.687→245.550/243.900 tokens/s,
with all128 generated IDs equal to the saved parent. Net measured QK-plus-pack
savings are0.647/0.508s; other stages vary and independent quality remains
open. [Actual port and matched evidence](GLM53-LATENT-QUERY-PACK.md).

Kyojin's shape-specific GEMM policy now has a bounded routed-Q2 tile trial:
the original-format Q2 down kernel improves about9.3% in two .155 original16K
traces, but both complete prefills are slower. The active tile48 is restored;
the exact 64-wide patch and evidence remain. This separates an isolated
kernel gain from a demonstrated serving gain.
[Measured result and decision](GLM53-ROUTED-DOWN64.md).

The F32 router adaptation uses the same wide-matrix policy but retains
original F32 weights/activations. On the unchanged original16K .155 diagnostic,
prefill rises221.015→238.687 token/s, while all336 router kernels fall
6.528→0.712s. Whole-model output diverges after22 generated IDs; the new
path remains default OFF and PREFILL-only. Decode code is unchanged.
[Implementation, exact comparison and limits](GLM53-ROUTER-MATRIX.md).

The BF16 wide-matrix adaptation replaces original BF16 dot groups with
first-party compensated WMMA, preserving original weights. Same16K prefill
197.706→221.015 token/s; decode7.615 is worse and output differs. The exact
comparison, quality limits and remaining targets are in
[the BF16 matrix report](GLM53-BF16-MATRIX.md).

The owner now makes Kyojin the primary optimization reference. The later
chunk KDA port imports two native numerical bodies with phase-specific C17
dispatch; its original16K diagnostic improves prefill but retains numerical
drift and a slower complete request. [Current implementation](GLM53-KDA-CHUNK.md).
The source review and parent measurements below are historical.

## Transfer inventory after the original16K router checkpoint

This inventory separates ideas already connected to actual LIE dispatch from
Kyojin mechanisms that still need an original-weight implementation. Current
costs are kernel sums in the [new .155 trace](../config/glm53-router-matrix-model16k-attribution.json);
they are not recoverable-time estimates.

| Kyojin mechanism | LIE status at `164093aa` | Next useful test |
|---|---|---|
| Dense causal WMMA in the first visible window | Connected via owned Qwen fragments, phase-gated | Recheck original-model quality; no broader context claim |
| Sparse latent QK/statistics then PV | Connected as two-pass HIP at Kyojin's 32-head/64-key QK and 16-key PV shape | QK 9.057s plus PV 8.017s: profile loads, occupancy and numerical alternatives before changing tiles |
| Native chunk64 KDA recurrence | Opt-in numerical port connected for long PREFILL | The model output still diverges; qualify state/continuation before promotion and study preparation/gate/output fusion |
| Wide BF16 projections and F32 router | First-party original-format WMMA paths connected, both default OFF | Test quality, then a matched context curve; router falls to 0.712s in the new trace |
| Small-first KDA gates and paired/concatenated input consumers | Not connected; original Q8_0 weights differ from Kyojin's F16 concatenation | Reuse one activation preparation across F_A/G_A/BETA and keep outputs live without adding persistent buffers; measure both phases |
| Fused KDA G_B projection with gated norm and grouped low-rank output | Not connected for original Q8_0 | Qualify original F32 gate/norm arithmetic and state first; target DECODE launch and traffic cost |
| Shape-specific GEMM solution selection | One manual original-format routed Q2 tile trial improves its kernel but not complete prefill; no tuning cache | Retain the 48-tile default and require a positive whole-request result before further shape selection |
| EXL3 MoE pack and speculative MTP decode | Their literal weight readers differ; original-format MoE tile reuse and layer-45 MTP are now connected as separate candidates | Adapt any remaining useful short-row or launch-sharing algorithm to Q8_0/Q2_K/IQ2_XXS and compare it on the original model; published EXL3 rates do not transfer |

The two largest present prefill numerical targets are sparse QK/PV (17.074s)
and routed IQ2/Q2 expert products (17.375s). Kyojin's EXL3 expert kernels
cannot read those antirez weight blocks directly; LIE's existing owned Qwen
compact IQ2/Q2 path remains the comparison. The unchanged decode code sees
9.715 tokens/s in the new sample, with no long Q8 dispatch; the previous
2.859s call is preserved as a measurement, not charged to the router path.

Follow-up implementation: the initial dense window now uses owned Qwen
attention WMMA. Four new GPU cases pass; the same .155 diagnostic improves
169.898→255.774 PP tokens/s, with setup regression and output drift retained.
The review below preserves the source findings and parent measurements that
motivated that port. [Actual implementation and full comparison](GLM53-DENSE-MHA.md).

Review date: 2026-10-08. Source checkpoint:
[Yamz-Labs/kyojin 9b43d671640f227277dad68002679f9857aba336](https://github.com/Yamz-Labs/kyojin/tree/9b43d671640f227277dad68002679f9857aba336).
This is source analysis, not a port or a new GPU result. LIE's measured
checkpoint remains `8ab441e897fcf7068072fceb9e9c74a7c3159878`.

Kyojin implements the relevant Flash architecture: NoPE MLA, compressed
pool selection, channel-wise KDA, mHC and the Flash layer schedule. Its
attention and recurrence kernels address substantial remaining LIE costs.
The first-party C17 executor, original antirez weights and existing benchmark
remain the integration boundary.

## Published performance and comparison limits

Kyojin reports GLM prefill of 634 / 637 / 613 / 589 / 567 tokens/s at
8K / 32K / 64K / 128K / 256K, with a 99.73 GB EXL3 pack on gfx1151.
Its Qwen 8K figure is 1481. These are external results, not matched LIE trials.
The benchmark record names commit `39dc956`, distinct from the code reviewed
here. It describes greedy generation, warmed dense-GEMM selection, cold
context prompts after one discarded request, and speculative decode. The
first GLM requests on a fresh installation are reported at 200-240 tokens/s.
[Figures](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/doc/figures.json),
[method](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/doc/benchmarks.md).

LIE's saved 169.898 tokens/s is one instrumented .155 diagnostic at physical
2048 input, one chunk of 2048, 128 autoregressive output tokens, no warmup or
prefix reuse. Different model representation, timed scope and state prevent
using the external rates as a measured speedup. The external curve is useful
evidence that the current LIE gap deserves further implementation work; it
does not establish a Qwen-to-GLM throughput multiplier.

## Highest-cost transfer candidates

Costs below are saved kernel sums from the unchanged LIE diagnostic, not
isolated estimates of recoverable time. DSA/KDA/BF16/router together cost
7.194345 seconds of the 12.054312-second prefill.

| Priority | Current LIE cost | Kyojin mechanism | Integration work |
|---|---:|---|---|
| 1: dense and sparse attention | 4.048208 s | Dense MHA for the initial all-visible window; tiled latent attention beyond the selection budget | Reuse owned Qwen WMMA building blocks, adapt Flash dimensions and dispatch, qualify arithmetic and causal state |
| 2: wide dense projections | BF16 0.991830 s + F32 router 0.791308 s | Shape-selected matrix GEMM, with exact-output selection among library solutions | Replace four-token grouping with the appropriate wide path while preserving stored formats and checking activation arithmetic |
| 3: KDA chunk recurrence | 1.362999 s including preparation/output | Native HIP chunk-64 WMMA and fused state/output update | Add GLM-specific intra-chunk matrices and gates, bounded scratch and recurrent-state validation |

### 1. The attention dispatch matters as much as the kernel

`MLAAttention._attend` chooses dense MHA when the causal visible span is at
most `index_topk`, the chunk is larger than 16 tokens and the prefill mode is
`mha` (default). With the original model's top-k 2048, a first 2048-token
chunk takes this route. Sparse selection begins when the visible span exceeds
the budget; an optional split applies dense attention to the eligible head
of a larger first chunk. The threshold is a token budget, not top-k times
the pooling factor.
[Dispatch](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/mla_attn.py#L1080).

The dense route expands a bounded tile of cached latents into per-head K/V,
then uses `_mla_prefill_mha2_kernel`: WMMA QK in 64-dimension pieces, bounded
output accumulators, a causal loop that stops at the last visible key, and
heavier query blocks scheduled first. It avoids materializing expanded K/V
for the entire context. The current default tile is BM64/BN32, eight waves,
DC64/DV256. Author comments report a 4.2x kernel gain over their older kernel,
with changed rounding and a greedy divergence; this is not a LIE result.
[MHA kernel and launcher](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/attention_fn/mla_triton.py#L837).

LIE currently evaluates two heads at a time over 512-dimensional latents,
using scalar F32 dots and ascending selected-slot output sums. At the saved
2048 point this costs 4.05 seconds in 11 launches. The trace reports 24 VGPRs
and zero scratch for that kernel: Kyojin's register-spill diagnosis must not
be misreported as a measured LIE spill. The missing matrix execution and
strided QK loads are concrete source differences.

Owned LIE/Qwen already contains `WmmaCausalAttentionKernel` in the retained
Q2 source, using head dimension 256, tiled K/V, online softmax and padded
shared memory. It is the first numerical reuse candidate, before translating
Triton. Its 24 query heads / two KV heads, GQA mapping and optional output
gate differ from Flash's 64 distinct expanded heads; constants cannot simply
be copied. Expanding Q8 K/V projections and reassociating MLA products also
changes rounding, so operator/state and original-model checks are required.

Beyond the dense window, Kyojin's actual default is **two-pass latent
attention**, not only the one-pass kernel described in its platform README.
It reduces QK in DC64 pieces, stores F32 scores in slices capped at 512 MiB,
then computes PV without repeated online accumulator rescaling. Default
head tile is 32; score/PV key tiles are 64/16. Query and probability operands
are narrowed for matrix operations. The cap must be expressed in LIE's C17
resource plan rather than introducing a hidden allocation. Skipping padded
invalid selection slots does not change prompt tokens; by itself it offers
little benefit for LIE's already bounded 2048-plus-tail selection.
[Sparse dispatch and kernels](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/attention_fn/dsa_triton.py#L1572).

### 2. Wide dense execution before tuning

`hgemm.cu` uses matrix GEMM for wide F16 inputs and weights, with F32
accumulation. On ROCm it searches solutions per shape, rejects outputs that
differ from its default GEMM, re-times finalists and caches a winner only
above a 3% gain. The key includes architecture and rocBLAS version. This is
kernel-choice caching, not prefix KV caching or expert caching.
[Dense GEMM selection](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/hgemm.cu#L110).

LIE's original BF16/F32 grouped path still handles only four tokens together.
Connecting a wide matrix path is the first task; a tuning cache alone cannot
fix that dispatch. Converting original BF16/F32 router weights to F16 is not
an exact port. Shape policy and exact-result selection are reusable ideas,
while the stored model formats and independent numerical checks stay intact.
No runtime tuning or dependency installation is enabled by this review.

### 3. KDA has a native HIP reference

The current `chunk_kda` code defaults to `EXL3_KDA_FUSE=3` for eligible
chunks of at least 512 tokens, despite the platform README still describing
mode 2. For BF16 contiguous K=V=128 inputs and chunk64 it tries
`kda_fused_h_o`; unsupported shapes or a HIP load failure fall back to Triton.
Optional `EXL3_KDA_PF_SPLIT` spill-reduction variants are off by default.
[Selection](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/vendor/fla/__init__.py#L161),
[HIP implementation](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/vendor/fla/hip/kda_fused_h.hip),
[optional variants](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/vendor/fla/hip/kda_fused_h_hip.py#L79).

Eight waves partition a value head's state columns and retain state in
registers. Chunk-local w/u preparation, output and state updates share LDS
and avoid writing several intermediates to global memory. Kyojin's matching
contract includes BF16 rounding points, F32 cumulative log2 gates, Aqk/Akk
triangular matrices and disabled FMA contraction. LIE currently performs a
sequential F32 recurrence per token. The HIP body is a useful numerical port
reference, but requires its chunk preparation and a comparison of final
state, split-chunk continuation and tails. Bitwise agreement with Kyojin's
Triton implementation does not establish agreement with LIE.

## Decode, scheduling and scope

The published GLM decode uses MTP speculation; it cannot be compared directly
with LIE's retained 8.956 autoregressive tokens/s. Prefill attention/KDA ports
must have phase-specific dispatch. For current LIE decode, Q8 vector kernels
cost 4.279 seconds and BF16/F32 vectors 2.276 seconds over 128 tokens;
DSA attention costs 0.947 seconds. Fused projection preparation and removal
of duplicate launches remain more relevant than enabling a prefill kernel
on one token. MTP requires its own verified state/acceptance implementation.

The saved prefill GPU gap is 0.154 seconds, while GPU kernels consume 11.898
seconds. Those gaps are not an isolated CPU/reactive measurement, and there
is no evidence that callbacks or extra host threads solve the dominant
prefill cost. C17 reactive ownership can queue dependencies and reuse retired
scratch; numerical tiling and fusion must still provide the compute gain.

Kyojin's EXL3 quantization and Q8R sidecars are not antirez
IQ2_XXS/Q2_K/Q8_0. Their readers and scale equations cannot be copied
verbatim, but their tile scheduling, row sharing and launch reduction remain
adaptation candidates. The original GGUF readers stay inside LIE; the
short-row Q8_0/Q2_K/IQ2_XXS adaptation and the different-operator mHC
adaptation are tracked in the
[port roadmap](GLM53-KYOJIN-PORT-ROADMAP.md). Owned Qwen expert/dense ports
remain in place. No external engine, Python/Torch/Triton runtime or model
conversion is introduced. Both reviewed license files are MIT and retained
with the selected source archive.

## Next bounded implementation and evidence

Start with attention on the existing physical 2048-token point. Preserve
the saved parent binary and input; qualify only the new candidate using the
existing operator fixtures and `synapse-lie-bench`. Verify actual dispatch,
causal selection, output/state and complete prefill time. Original weight
formats and token normalization do not change. A dense-window improvement
does not qualify the sparse path or the context curve; those remain separate
steps after the point diagnostic.

[Machine-readable review and source hashes](../config/glm53-kyojin-audit.json),
[current measured LIE comparison](GLM53-DENSE-Q8.md).
