<!-- SPDX-License-Identifier: MIT -->

The latest matched GLM original-Q2 16K checkpoint is **481.909 prefill / about
15.1 ordinary decode tok/s**. The next Kyojin-inspired original-Q8
[BN256 prefill tile](docs/GLM53-Q8-BN256-WAVE16.md) has a GPU-masked,
hash-pinned bench pair ready for an original-model comparison; it has no
measured performance result yet.
An offline [MTP burst-cost summarizer](docs/GLM53-MTP-BURST-TRACE.md)
is ready to rank the separate draft/verify/correction trace once the
original-model diagnostic is admitted; traced intervals are not PP/TG rates.

The [original-Q8 rocBLAS shape scan](docs/GLM53-Q8-ROCBLAS-SCAN.md) found
7.49% GEMM-only improvement on two reached GLM prefill shapes, below the
40.56% needed to offset reconstruction and conversion. The original-Q2
model path remains on its selected I8 WMMA kernel.

An opt-in [original-IQ2 arithmetic sign-mask port](docs/GLM53-IQ2-ARITH-SIGNS.md)
removed four static sign-table loads in the reached paired prefill kernel,
but its original-model 16K comparison measured **467.032→466.174 PP tok/s**.
The switch stays OFF; ordinary decode used an unchanged kernel.
The next [gfx1151 counter calibration](docs/GLM53-COUNTER-CALIBRATION.md)
has a GPU-masked synthetic probe ready to distinguish executed VALU, LDS
and global-load instructions before attributing the GLM hot paths. It is
not a model or throughput result.

The [ordered original-IQ2 decode port](docs/GLM53-IQ2-ORDERED-DECODE.md)
adapts the previously measured Qwen packed-sign vector dot to GLM's reached
decode kernel. Its original-Q2 16K comparison improves plain AR decode
**14.478→15.104 tok/s (+4.322%)**; the named Kyojin profile selects it for
decode only. The full context curve remains open.

The [detailed Kyojin convergence roadmap](docs/GLM53-KYOJIN-CONVERGENCE-ROADMAP.md) lays out the PP, plain-AR decode and separate MTP targets, with Q2-specific ports and phase-only promotion rules. The [complete kernel-cost roadmap](docs/GLM53-KYOJIN-PORT-ROADMAP.md#complete-current-cost-roadmap--2026-10-12) maps all 89 saved-profile prefill/decode kernel entries and cross-references historical traces, whole-model comparisons, phase-specific screens and published Kyojin rates. The [full kernel map](docs/figures/glm53-all-kernel-roadmap-20261012.csv) retains both traces and call counts. The [IQ2 depth-two prefetch screen](docs/GLM53-IQ2-PREFETCH-DEPTH2.md) did not improve matched 16K prefill and is not promoted.

The latest [selected-binary cost profile](docs/GLM53-CURRENT-PROFILE-20261013.md)
ranks the remaining original-Q2 16K prefill and decode kernels on the exact
467.560 PP / 14.480 AR TG control binary. Routed IQ2/Q2 cost 10.090 s of
prefill GPU time; Q8 decode pipelines plus other Q8 vectors cost 3.834 s
per 128 tokens. The matched
original-IQ2 [CTA table-staging screen](config/glm53-iq2-lds-table-core16k-157-20261013-r1-results.json)
measured 455.252→444.084 PP tok/s; the opt-in switch stays off.
The [KDA output-packing path](docs/PROGRESS.md) combines prefill KDA
normalization with Q8_1 packing for the original Q8_0 output projection.
Its matched 16K screen gained 1.174% PP and the explicit performance profile
selects it for prefill. A separate opt-in Kyojin-inspired F16 Q/K/V
intermediate uses the original Q4_K Q/K and Q8_0 V weights. Its first model
screen failed because of an incorrect Q/K binding; the corrected path compiles
and passes focused C17 tests. The matched [16K model screen](config/glm53-kda-qkv-f16-core16k-157-20261013-r2-results.json)
measured 467.560→465.783 PP tok/s and keeps the option OFF.
The corrected [Kyojin MoE path audit](docs/GLM53-MPW2-ORIGINAL-BLOCK-PORT.md)
shows that the selected original IQ2_XXS/Q2_K prefill kernels already use
wave-private weights and double-buffered activations. Remaining candidates
concern reached-shape layout/occupancy, tuned dense Q8 GEMM and the already
two-pass sparse QK/PV; the current composition profile is now linked above.
An opt-in [IQ2 activation XOR layout](docs/GLM53-IQ2-ACT-XOR.md) ports the
remaining Kyojin LDS mapping to the selected paired BM128/BN128 prefill tile.
It compiles without spills, but its matched original-Q2 16K screen loses
**468.093→453.039 PP tok/s (−3.216%)**; one-token decode stays flat.
The switch remains OFF.
An opt-in [uniform IQ2 token-tile schedule](docs/GLM53-IQ2-UNIFORM-TILES.md)
now adapts Kyojin's block-uniform row-group idea to the original Q2 model.
Its GPU-masked build and focused host tests pass, but matched original-weight
prefill falls **467.721→414.967 tok/s (−11.279%)**; decode stays flat.
The switch remains OFF in the selected profile.
An opt-in [sparse-PV probability-sharing screen](docs/GLM53-PV-PRECOMPUTE.md)
reuses F16 probabilities across the two selected prefill output-split CTAs.
Its matched original-Q2 16K run measured **468.043→461.031 PP tok/s
(−1.498%)** with flat ordinary AR decode, so this global-pass variant
also stays OFF.
An opt-in [original-Q8 reconstruction/GEMM candidate](docs/GLM53-CURRENT-PROFILE-20261013.md)
adapts Kyojin's temporary F16 plus ROCm library-GEMM schedule to two reached
GLM prefill shapes. It retains original Q8_0 weights and the existing decode
route. Matched local builds and C17/sanitizer fixtures pass; its matched
16K model screen measured 452.568→436.578 PP tok/s and keeps it OFF.
Its later [per-shape rocBLAS scan](docs/GLM53-Q8-ROCBLAS-SCAN.md) measured
only **7.49% GEMM-only gain** against a **40.56%** full-operator break-even;
the native Q8 route remains selected. The frozen scan skipped its numerical
comparison for valid negative rocBLAS indices; that diagnostic is explicitly
unqualified and the probe/reviewer are corrected.
The matched
original-Q2 16K wave-router pair improves batched prefill
**441.780→454.048 tok/s (+2.777%)**. A separate decode-only pair improves
AR TG **13.572→14.465 tok/s (+6.577%)**. The named Kyojin profile selects
the wave router independently for batched prefill and one-token decode.
[Prefill result](config/glm53-route-top8-wave-core16k-157-20261013-r1-results.json)
and [decode result](config/glm53-route-top8-wave-decode-core16k-157-20261013-r1-results.json)
remain separate from the historical 428.599 PP / 12.195 TG baseline.
An opt-in depth-two prefetch for the currently selected BM128/BN128 IQ2 tile
has a GPU-masked Release build and a target-only device-code change with no
spills. Its matched original-Q2 16K comparison measured
**454.401→449.079 PP tok/s (−1.171%)** and remains OFF; the earlier negative
prefetch screen used a different BM256/BN64 tile.
[Static audit](config/glm53-iq2-prefetch-bn128-codegen-20261013-r1.json) and
[original-model result](config/glm53-iq2-prefetch-bn128-core16k-157-20261013-r2-results.json).
The saved profile now [attributes Q8 I8 cost by reached shape](config/glm53-q8-shape-attribution-20261013.json).
An exact-shape original-Q8 BN64 tile measured **455.211→452.356 PP tok/s
(−0.627%)** at 16K with unchanged AR decode and remains OFF.
[Matched result](config/glm53-q8-bk4-bn64-core16k-157-20261013-r1-results.json).
The next isolated original-Q2 down BN64 port assigns two output-row groups
per wave, adapting Kyojin's activation reuse. Its matched 16K original-model
screen measured **455.057→449.191 PP tok/s (−1.289%)** and left AR decode
unchanged, so it remains OFF. The port introduced private scratch traffic.
[Static audit](config/glm53-q2-down-wave4-codegen-20261013-r1.json),
[matched result](config/glm53-q2-down-wave4-core16k-157-20261013-r1-results.json).
The older original-Q8 wide F16 prefill path has now been rechecked on the
original model without treating its FP64 fixture flags as a performance veto.
It regressed matched 16K prefill **455.254→449.121 tok/s (−1.347%)**; AR
decode stayed near 14.48 tok/s on its unchanged path. The option remains OFF.
For the tested prompt, both candidate runs changed the first generated token
relative to both controls; this is an output diagnostic, not a quality score.
[Result](config/glm53-q8-wide-f16-core16k-157-20261013-r1-results.json).
A separate original-Q8 K4096 decode port shares Q8_1 activation blocks
between two output rows. It reduced static global-load instructions without
spilling, but the matched original-model 16K screen measured **14.479→14.361
AR TG tok/s (−0.811%)**. It also remains OFF.
All four runs produced identical 128-token sequences.
[Static audit](config/glm53-q8-decode-rows2-codegen-20261013-r1.json),
[matched result](config/glm53-q8-decode-rows2-core16k-157-20261013-r1-results.json).

Before the BN128 selection, the GLM candidate composition measured
**436.074 PP / 13.599 AR TG tok/s** on the original Q2 16K benchmark.
The retained October 11 reference was
**428.599 / 12.195**: observed progress of **+1.74% PP / +11.52% TG** between
windows, using per-request medians in both rows. The isolated latest PV change
contributes **+1.25% PP** against its own control and is selected for prefill
only; its unchanged decode route already measured 13.595 tok/s. Its original
remote review failed on a missing staged receipt; replaying the unchanged
reviewer locally with that pinned receipt passed, with all 46 collected hashes
verified and no repeated inference. The failure remains recorded.
[PV results](config/glm53-pv-lds-double-core16k-157-20261012-r2-results.json).

An additional Q8 K4096 triple-group experiment measured **13.589→13.552 AR TG
tok/s (−0.27%)** against its own saved control and remains OFF. This marginal
loss does not undo the earlier decode gain from about 12.2 to 13.6 tok/s.
[Complete Q8 comparison](config/glm53-q8-triple-core16k-157-20261013-r1-results.json).
A separate original-Q8 three-group decode trial targeted only K8192 and
K16384 while K4096 keeps its selected two-group route. Its GPU-masked build
and static code audit passed, but a matched original-model screen measured
**13.5753→13.5655 AR TG tok/s (−0.072%)**. It remains OFF in the named profile.
[Long-shape result](config/glm53-q8-decode-triple-long-core16k-157-20261013-r1-results.json).

The first original-IQ2 activation-fragment lookahead adapted from Kyojin's
`mpw2x` schedule was tested on the same original-model 16K contract. Its own
saved-binary control measured **437.235 PP tok/s** and the candidate
**432.720 (−1.033%)**; AR decode was unchanged at about 13.56 tok/s. The
option remains OFF. The pair differs in one build option, all four requests
and independent review passed, and the GPU/lease window is externally closed.
The extra 48 VGPR and duplicated static full/partial WMMA path make a narrower
row-group specialization the next source candidate, without treating the
static count as proof of the runtime slowdown.
[IQ2 screen](config/glm53-iq2-act-fragment-core16k-157-20261013-r1-results.json).

The revised V2 IQ2 schedule cut the target kernel from 203 to 163 VGPR and
from 56 to 32 static WMMA, but its original-Q2 16K ABBA screen still measured
**437.029 OFF / 433.816 ON PP tok/s (−0.735%)**. Decode dispatch was unchanged
at about 13.566 tok/s. Both ON PP samples were slower than both controls, so
V2 also stays OFF. All four original-model requests and the independent review
passed; 47 artifacts hash-verified and the `.157` five-lock window was strongly
closed. The saved OFF binary was device-audited equivalent across the source
revision. [V2 result](config/glm53-iq2-act-fragment-v2-core16k-157-20261013-r2-results.json).

A separate Kyojin-inspired row/token geometry adapted to the original IQ2
blocks measured **437.208 OFF / 438.233 ON PP tok/s (+0.234%)** in a matched
16K ABBA screen. The named candidate profile selects BM128/BN128 for wide
prefill expert buckets; AR decode dispatch is unchanged and measured
13.5721/13.5713 tok/s. This small prefill gain is provisional until composed
and longer-context measurements. All four requests, independent review, 47
artifact hashes and post-release resource checks passed.
[BN128 result](config/glm53-iq2-pair-bn128-core16k-157-20261013-r1-results.json).

The original-Q2 down BN64 tile, with the packed pipeline and IQ2 BN128 held
fixed, measured **439.420→441.750 PP tok/s (+0.530%)** on a matched 16K
ABBA screen. AR decode was unchanged at about 13.573 tok/s. The named
candidate profile selects BN64 for wide prefill only; longer contexts and
the accumulated composition remain to be measured.
[Q2 down result](config/glm53-q2-down-bn64-packed-core16k-157-20261013-r1-results.json).

The original-Q8 [short-row MTP kernel](docs/GLM53-Q8-SHORT-ROWS.md) measured
**6.415 versus 6.215 decode tok/s (+3.22%)** on the antirez GLM Q2 model at
16K, with prefill unchanged. The paired-head [DSA AR decode kernel](docs/GLM53-DSA-DECODE-PAIR-HEADS.md)
measured **12.962 versus 12.825 tok/s (+1.07%)** without MTP. Both are
selected by the explicit Kyojin candidate profile for their respective
runtime paths; their combined performance and task quality remain open.
An additional opt-in [small-batch expert preparation](docs/GLM53-KYOJIN-PORT-ROADMAP.md)
removes one routed compaction launch for two- or three-token MTP verification;
its HIP kernel compiles, and its original-model performance is unmeasured.

The combined GLM `BF16_MATRIX` + `ROUTER_MATRIX` prefill path measured
**388.754 versus 317.331 tokens/s (+22.508%) at 128K** on the original
antirez Q2 model. Four C1 requests used identical physical IDs and chunk2048;
plain decode stayed at 12.168 tokens/s. Generated IDs differed across arms,
so task quality remains unassessed. [Full comparison and closure](config/glm53-bf16-router-combined-core128k-157-20261012-r2-results.json).

An opt-in [MTP verification output-head batch](docs/GLM53-MTP-VERIFY-BATCH-HEAD.md)
now projects two or three verified rows together through the existing
original-Q8 batched kernel. A matched original-model 16K test on `.157`
measured 6.213 versus 6.105 MTP decode tokens/s (+1.780%) with unchanged
draft acceptance; the explicit Kyojin candidate profile selects it. The earlier
[predictor-tail history](docs/GLM53-MTP-PREDICTOR-HISTORY.md) and prime-norms
experiments regressed MTP decode in matched 16K screens and remain OFF.
An [opt-in MTP burst trace](docs/GLM53-MTP-BURST-TRACE.md) now separates
draft, verification, commit and correction time for the next admitted
diagnostic; it is disabled in normal PP/TG measurements.

The isolated GLM `ROUTER_MATRIX` prefill path measured **421.184 versus
379.744 tokens/s (+10.913%) at 16K** and **389.141 versus 352.582
(+10.369%) at 128K** on `.157`, each from four same-window original-model
C1 requests with fixed physical IDs, chunk2048 and cache off. Decode uses
an unchanged route; generated IDs differ between arms, so task quality is
unassessed. [16K result](config/glm53-router-matrix-core16k-157-20261012-r1-results.json),
[128K result](config/glm53-router-matrix-core128k-157-20261012-r1-results.json).

At 16K, the isolated `KDA_BLOCK_INVERSE` path with fused KDA preparation
disabled measured **420.071 versus 405.810 prefill tokens/s (+3.514%)** on
the original GLM Q2 model. This is a retained prefill candidate; the fused
preparation path bypasses the inverse and still needs a direct comparison.
[Complete samples](config/glm53-kda-block-inverse-core16k-157-20261012-r1-results.json).

An isolated `BF16_MATRIX` 16K comparison measured **412.369 versus 370.974
prefill tokens/s (+11.159%)** with equal physical input and prefill work.
The OFF arm stopped generation after 12 tokens, so only prefill is comparable;
the frozen full reviewer failure is retained alongside a separate prefill
review. [Complete result](config/glm53-bf16-matrix-core16k-157-20261012-r1-results.json).

An isolated original-model GLM 16K C1 comparison on `.157` measured
**422.091 versus 387.062 prefill tokens/s (+9.050%)** for the prefill-only
`PV_HEAD64` path, with matched saved binaries and 16384 physical token IDs.
Decode remained 12.790 versus 12.795 tokens/s. All four requests, independent
review, artifact hashes and post-release GPU/lease checks passed.
[Complete 16K samples](config/glm53-pv-head64-core16k-157-20261012-r1-results.json).
An isolated `.157` 2K ABBA test of decode-only `DECODE_INDEX_WAVE` measured
**12.8769 versus 12.8270 decode tokens/s (+0.389%)** with two samples per
arm; prefill dispatch was identical and its movement is not attributed to
the switch. [Complete 2K decode samples](config/glm53-dsa-wave-core2k-157-20261012-r1-results.json).

The GLM Q8 decode path has now been tested within the wave-scoring and
split-key composition. A same-input 2K ABBA screen on `.157` measured
**12.843 versus 12.751 decode tokens/s (+0.72%)** with two samples per arm.
The candidate exceeded both controls in each decode sample; prefill uses an
identical dispatch and its −1.19% movement is not attributed to Q8. This
small contribution also appears at 128K: **12.149 versus 12.053 decode
tokens/s (+0.79%)** against a fresh Q8-OFF control on the same physical
prompt. The older control would have suggested +3.98%, but a non-Q8 candidate
also moved decode by +3.16%, exposing temporal drift. The combined wave and
split-key profile retains Q8 as an opt-in decode-only contributor; these
screens do not establish the full-composite advantage over an all-off baseline.
[2K samples](config/glm53-q8-composite-core2k-157-20261012-r1-results.json),
[128K bracket](config/glm53-q8-composite-128k-157-20261012-r2-control-results.json).

The earlier [original-Q8 decode experiment](docs/GLM53-Q8-DECODE-PIPELINE.md)
loads two independent K groups per iteration and keeps prefill on its existing
path. On `.157`, fixed 2K/C1/chunk2048/TG128/cache0 with `synapse-lie-bench`,
revision r2 observes **12.224 TG tok/s** versus the saved **12.142** (+0.68%).
Prefill measures **295.477 versus 347.775 tok/s**; this unexplained slowdown
is retained. Revision r1 measured 347.743 PP / 11.311 TG. These single
observations establish no substantial or repeatable gain, so the option stays
OFF. Both source revisions and measurements remain available. Three focused
CPU fixtures pass in Release and ASan/UBSan; task evaluation remains grouped
at the end. [Complete timings and closed GPU windows](config/glm53-q8-pipeline-157-20261010-results.json).

The current [GLM Kyojin composition](docs/GLM53-KYOJIN-PORT-ROADMAP.md)
measures **362.91 prefill tok/s at 2K on `.155` localhost**, versus **257.37**
for the saved same-input control (**+41.01%**). Plain decode measures
10.43 versus 10.11 tok/s; total request time is 26.10 versus 30.99 seconds.
The first composed build measured 368.61 PP before the MTP build-admission
fix. All individual observations are retained, without averaging or
rebuilding/rerunning the control. This is a short-context screening result,
not a new long-context curve or statistical/task qualification.
[Complete measurements and receipts](config/glm53-composed-core2k-155-20261010-results.json).
The [incremental GLM test register](docs/GLM53-INCREMENTAL-TESTS.md) tracks
each prefill and decode switch before composing small gains.
The current original-Q2 16K prefill checkpoint is **481.909 tok/s** and the
separately screened one-token decode checkpoint is **15.104 tok/s**. The
[Kyojin convergence roadmap](docs/GLM53-KYOJIN-CONVERGENCE-ROADMAP.md) tracks
the 600 tok/s prefill milestone and the unresolved longer-context curve.
An [isolated IQ2 live-tile candidate](docs/GLM53-IQ2-LIVE-TILES.md) now builds
behind a default-OFF prefill switch; it has no model timing yet. An optional
expert occupancy diagnostic is ready to determine whether its Kyojin-style
6/7/8-tile cases actually occur often in GLM routing.

Prefill/decode composition is independently selectable for Qwen projections:
`LIE_GLM53_QWEN_PROJECTIONS_PREFILL` and
`LIE_GLM53_QWEN_PROJECTIONS_DECODE` let a build keep a gain in one phase
without forcing the same route into the other. The earlier experiment audit
and current dispatch matrix are in
[GLM phase optimization](docs/GLM53-PHASE-OPTIMIZATION.md).
GPU submission scopes also have `LIE_GLM53_GPU_SCOPES_PREFILL` and
`LIE_GLM53_GPU_SCOPES_DECODE`; the legacy `LIE_GLM53_GPU_SCOPES` option
supplies defaults for both. The batched prefill graph currently submits its
scope unconditionally, so its prefill switch is not a standalone batch
performance comparison. `LIE_GLM53_FUSED_DECODE` separately selects the
scope-dependent fused heads/experts, allowing truthful decode scope tests with
fusion held OFF. Build IDs distinguish one-phase variants.

The subsequent [packed Q2 down experiment](docs/GLM53-Q2-PACKED-PIPELINE.md)
retains compressed codes and reuses the wave pipeline. Two unchanged 2K
requests measure 253.76 and 367.20 PP tok/s, with 10.56 and 6.61 plain TG.
A diagnostic trace exposes a 2.278-second call in an unchanged projection;
the cause of the variation is unresolved. All samples remain visible, and
the option stays experimental rather than replacing the reference above.

The same saved binaries have now been measured at 2K on **`.157`**. The
packed candidate reaches **350.10 PP / 12.10 plain TG**, versus **347.77 /
12.14** for an unchanged-control repeat: **+0.67% PP, −0.34% TG**, without
statistical qualification. The initial control (175.50 PP, 254.96-second first
token) is retained in the complete table; its large initial delay does not
establish a doubled kernel speed. No binary was rebuilt and the candidate
was not repeated. [All three observations and closure receipts](config/glm53-q2-packed-157-20261010-results.json).

The explicit [CMake profile](cmake/glm53/KyojinCandidate.cmake) combines KDA
block inversion, paired IQ2 BM256, 64x128 direct DSA scoring and wave decode
with the existing Qwen/matrix/PV paths. It overrides stale experiment flags.
The recent fused-KDA tests had the last four selections disabled and were
isolated fusion screens, not the cumulative candidate. Fused preparation
remains selectable after mixed measurements. MTP provider code is compiled;
the benchmark's previously disabled CLI/worker admission is now connected
through `LIE_GLM53_MTP`. Runtime use still requires explicit `--model-mtp`.
Further original-model MTP optimization and grouped integration/task
evaluation remain pending.
`LIE_GLM53_Q8_SHORT_ROWS` adapts Kyojin's multi-row weight reuse to original
GLM Q8_0 dense matrices with two or three MTP rows. Its original-model rate
and output differences are recorded above; the remaining original-Q2/IQ2
short-row roles and integrated context curve remain open. The `.157` 16K/128K
measurements below are separate historical references.

The saved **`.157`** 16K/128K original-GLM Q2 comparison measures **371.247
prefill tok/s at 16K**, against 261.577 for the saved parent (**+41.926%**),
and **330.537 at 128K**, against 264.387 (**+25.020%**). Decode stays near
11.82 / 10.13 tok/s respectively. The same saved binaries and physical IDs
use 2048-token chunks, C1, TG128 and cache off; these are single ordered
samples with task quality unassessed. The opt-in candidate combines
BF16/router matrix prefill and the IQ2 wave pipeline, with decode dispatch
unchanged. All four requests and independent review exit 0; the GPU window
is strongly closed and all five original leases released.
[Full table and timings](docs/GLM53-MATRIX-IQ2-REOPENED.md),
[PP/TG graph](docs/figures/glm53-matrix-iq2-reopened-157.png),
[CSV](docs/figures/glm53-matrix-iq2-reopened-157.csv).

The latest original-GLM Q2 candidate on `.155` combines compensated
BF16/router matrix prefill with a paired-IQ2 wave pipeline. At canonical 16K
it measures **274.629 PP / 10.300 TG tok/s**, versus **196.370 / 9.972** for
the saved current parent in the same session (+39.853% observed PP).
These are single ordered samples; task quality remains unassessed and
decode code is unchanged. Matrix options remain experimental and default
OFF. [Full comparison, all timers and import scope](docs/GLM53-MATRIX-IQ2-REOPENED.md).
The same candidate at canonical 128K measures **240.599 PP / 8.231 TG tok/s**,
against the earlier same-host parent at **194.931 / 8.549**. That historical
comparison is +23.428% PP and -3.720% TG, with no decode gain or task-quality
verdict. [Updated PP/TG graph](docs/figures/glm53-matrix-iq2-reopened-155.png).

The GLM-5.3-Flash antirez Q2 `lossless-head64` binary completed C1/TG128
benchmarks on `.155`: at 128K, **183.666 PP / 8.380 TG tok/s**; at 256K,
**159.703 PP / 6.394 TG tok/s** in the earlier control. A separate opt-in
DPP/256-CTA candidate measured **194.931 PP / 8.549 TG tok/s at 128K**.
At 256K, chronological candidate/control/candidate prefill samples are
**178.718 / 173.837 / 178.813 tok/s** (candidate +2.807% and +2.862%
against the intervening control); decode is **6.459 / 6.842 / 6.326 tok/s**.
The older control rose 8.850% on repetition, so its difference from the
candidate is not an attributable speedup. All 128 output IDs match, and the
candidate's 16K F32 quality frontiers are byte-exact. These are one-sample
core rates per point with cache off, not HTTP or a statistical speedup claim.
[Candidate result and evidence](docs/GLM53-INDEX-DPP-CAP256-155.md). The separate
[256K kernel profile and graph](docs/GLM53-256K-PROFILE.md) attributes the
long-context cost; `.157` was not used for these points.
The [cap128/cap64 component screen on .155](docs/GLM53-INDEX-REFINE-CAP128-155.md)
finds cap128 4–13% faster than cap256 for exact refinement in six synthetic
128K/256K cases with complete F32 score equality. Cap64 regresses in mixed
and all-pass cases. The original-model cap128 16K quality frontiers are
byte-exact. The canonical cap128 model run measured **169.559 PP / 6.660 TG
tok/s at 256K**, below both saved cap256 prefill samples; this failed its
frozen performance screen, so cap128 was not promoted.
An [exact F32 router group8 screen](docs/GLM53-DIRECT-F32-GROUP8.md) also
failed its paired component gate: 16.583 ms versus a 16.524 ms rechecked
group4 control. It did not trigger a model run, and the active code remains
the measured group4 version.
An [LDS key-tile screen](docs/GLM53-INDEX-SCORE-LDSKEY.md) increased index
WMMA scorer register use on gfx1151, so it stopped before a GPU test.
The [256K priority analysis](docs/GLM53-256K-NEXT-PRIORITIES.md) ranks
remaining work by measured kernel time and the minimum stage reduction
needed to move complete prefill by 2%.
An opt-in [BF16 index-only group8 component](docs/GLM53-BF16-INDEX-GROUP8.md)
reduces host-mapped synthetic index-query latency by 6.832% on `.155` with
byte-exact F32 outputs. It has no original-model PP/TG result and remains OFF.
The [128K original-model candidate diagnostic](docs/GLM53-INDEX-128K-CANDIDATES.md)
shows only 5.814% of visible index scores require exact F32 rescoring; its
paired 256-CTA grid improves one sparse component but regresses the full
fallback, so the option remains OFF.

The default-OFF GLM bounded-WMMA indexer has a prepared
[F16 subnormal numerical gate](docs/GLM53-INDEX-WMMA-NUMERIC.md). Its gfx1151
fixture compiles locally but has not run, so it establishes no long-context
quality or performance result.

GLM's saved-binary [lossless 16K comparison](config/glm53-lossless-rate-157-r3-results.json)
completed on .157 with the same physical IDs: prefill 269.83 tokens/s for
the saved control, 272.10 for lossless imports and 284.97 for imports plus
sparse-PV head64 (+5.61% versus control). Decode stays near 11.9 tokens/s
and all 128 generated IDs match. The 284.97 result belongs to a frozen
opt-in binary; the generic GLM build has those performance options OFF.
These are single ordered samples; the
whole-wall control has an unexplained 11.92-second residual outside measured
prefill/decode, so its larger apparent wall gain is not a kernel-gain
estimate. [Timer and long-context source analysis](config/glm53-16k-timer-long-context-audit.json)
finds a longer first-token delay without attributing its cause and counts 65×
more index score cells but 9× more sparse-PV query rows at 128K than at 16K;
these counts are not 128K rates. The window is strongly closed. The
earlier eight-command gate was
superseded after its F16 Q2 arm diverged in the .155 original-model check.
An independent [four-row F32 prefill scorer](docs/GLM53-INDEX-ROW4.md) is
default OFF and compiles locally with GPU masked. Its GPU numerical and
performance gates remain open.

The [GLM sparse-PV 64-head import](docs/GLM53-PV-HEAD64.md) is default OFF.
It shares each selected value tile across all 64 heads in one CTA. An
offline gfx1151 build keeps QK exact and PV at 136 VGPR with no spill;
the nominal value requests halve, but the 512-thread CTA has a plausible
register-residency cost. HIP occupancy hints generated byte-identical device
code. The source-requested value loads halve from 5,548.061 to 2,774.030 GiB
at a complete 128K prompt and from 11,184.186 to 5,592.093 GiB at 256K;
these are not measured DRAM bytes. The later one-sample PP/TG result is
above. All 129 F32 frontiers match the saved control at 16K on .155;
broader quality and repeatability remain open. A separate default-OFF [double-LDS PV
candidate](docs/GLM53-PV-LDS-DOUBLE.md) cuts one source barrier per value tile
with unchanged WMMA order and no compiled spill; it has only a masked local
build and needs numerical and direct component timing before a model run.

A [four-projection KDA shared-Q8 source screen](docs/GLM53-KDA-SHARED-Q8-FOUR.md)
is retained as an unapplied patch. The earlier original-model F_A/G_A trial
saved only 0.049 s of quantization per 16K and did not improve complete
prefill; extrapolating the larger group gives about 0.147 s, so it is not
added to the final integration gate. No new GPU rate is claimed.

The historical [GLM source-import final gate](config/glm53-source-import-final-gate-r3-plan.json)
froze the saved index-WMMA comparator, two composed builds and a lossless
PV-head64 arm on the original 16K IDs. Its `.155` functional gate found both
lossless arms F32-exact and the Q2-F16 arm divergent. A later `.157` window
measured the three lossless rate arms above; the eight-command gate was not
run as originally planned.
The [frozen-binary audit](docs/GLM53-FINAL-GATE-STATIC-AUDIT.md) verifies that
PV-head64 changes only PV and the Q2-F16 arm changes only its intended Q2
instances and combiner; the shared historical `--build-info` ID does not
distinguish these SHA256-pinned arms.
Direct inspection of those frozen executables shows the compact-IQ2 import
crosses a gfx1151 VGPR allocation threshold (102→96); the Q2 F16 output
crosses 96→97 but remains under the same register/LDS CTA ceiling in the
static model. [Resource receipt](evidence/glm53-import-final-resource-screen-r1/receipt.json).

The [GLM routed Q2 F16-output import](docs/GLM53-Q2-HALF-OUTPUT.md) is default
OFF. It adapts the retained LIE/Qwen storage path to the original antirez
Q2 down and ordered GLM expert combiner. Offline gfx1151 builds preserve all
six IQ2 bodies and the old F32 combiner; GPU quality and rate tests wait for
the grouped final gate. The added F16 rounding boundary can change logits.

The [GLM sparse-PV paired-probability import](docs/GLM53-PV-PACKED-PROBS.md)
is default OFF. Offline gfx1151 compilation confirms an aligned F16 pair
store with unchanged QK body and no extra registers or spill. Numerical,
model and performance integration waits for the final grouped test window.

The [GLM original-IQ2 compact-prefetch import](docs/GLM53-IQ2-COMPACT-PREFETCH.md)
remains default OFF outside the explicit candidate profile. Its composed
superblock-scale reuse measured **+0.71% prefill** at 16K on the original Q2
model, with decode unchanged within measurement variation; the
[KyojinCandidate profile](docs/GLM53-IQ2-COMPACT-SCALE-REUSE.md) now selects it
only with batched prefill.

An independent [80-token paired IQ2 prefill tile](docs/GLM53-IQ2-PAIR80.md)
is also default OFF. It reduces the C17 full-chunk task bound from 539 to 489
without spilling the paired kernel in an offline gfx1151 build. Actual live
task reduction, numerical results and PP/TG remain unmeasured.

The [source-led GLM comparison](docs/GLM53-LIE-KYOJIN-COMPARISON.md)
separates LIE's original-weight 16K trace from Kyojin's published steady-state
EXL3 and speculative-decode figures. A follow-up checks that LIE's `.155` and
`.157` plans use identical physical IDs despite different JSON-file and
little-endian-array hashes. The Kyojin pack mixes 2.05/3.05 bpw by layer;
similar stored pack sizes and 32-bit register width do not imply equal
instruction or memory cost. Existing LIE expert grouping and two-pass
attention, the large remaining GPU costs and a rejected offline PV source
cleanup are recorded. The saved trace now distinguishes stable paired-IQ2
cost from isolated long Q2 and dense-Q8 dispatches and resolves dense-Q8 time
by actual GEMM shape. A [decode dispatch audit](docs/GLM53-DECODE-STALLS.md)
locates three isolated long calls; a [same-binary comparison](docs/GLM53-PAIRED-STALLS.md)
isolates the large timing variation and ranks Q8 decode vectors and paired
IQ2 prefill as the leading consistent kernel costs. The recorded rates stay
unchanged. A [Q8 packed-traffic and uniform-loop codegen audit](docs/GLM53-Q8-DECODE-TRAFFIC.md)
maps the decode roles to original weights. These reviews ran no GPU job or
promoted option.
The same audit now checks hipBLASLt against the original Q8_0/Q8_1 blockwise
scale contract: INT8 and gfx1151 support alone do not make a plain GEMM
equivalent to LIE's fused native-WMMA projection.

The [original-Q8 placement component](docs/GLM53-Q8-PLACEMENT-COMPONENT.md)
measured 28 tensors in seven leading decode roles on .157 with the same native
ROCm Q8 vector function as the saved control. All F32 output pairs match;
the [same-order analysis](docs/GLM53-Q8-PLACEMENT-RESULTS.md) finds no
consistent material benefit from copying weights. Model-level PP/TG and 1M
fit remain unmeasured.

For long contexts, a [query-tiled DSA score-backing audit](docs/GLM53-INDEX-SCORE-TILING.md)
identifies a source-level route from a 2 GiB score buffer to 512 MiB at 1M
while retaining the numerical kernels. The default-OFF source candidate now
supports both the existing F32 scorer and a separate WMMA/bounded-refinement
route. The F32 tiled and untiled builds have byte-identical device code; the
tiled build passes focused host geometry/sanitizer tests. Extra index launches
remain. At 128K/256K/1M, its one-row F32 scorer has 256 times the WMMA
workgroups per full chunk, so this path is a memory control pending GPU rate;
neither route has a long-context original-model GPU result or fit proof.
The [benchmark capacity contract](docs/GLM53-LIE-BENCH.md) also distinguishes
prompt length from output headroom: a 1M physical prompt plus TG128 exceeds
the GLM provider's current 1M capacity, while the shared core caps capacity
at 266,240.
The existing GLM tokenizer CLI can now read a rendered prompt from a bounded
file, allowing real 128K and 256K physical IDs to be prepared for
`synapse-lie-bench` without an oversized shell argument. Exactly 131,072 and
262,144 physical IDs from the original GLM tokenizer are now frozen; no
128K/256K performance is now measured on `.155` with the frozen opt-in
binary; see the canonical points above. The generic build remains separate.
An [opt-in candidate-count diagnostic](docs/GLM53-INDEX-CANDIDATES.md) is
prepared to measure how many approximate index rows need exact F32 refinement
on the original model. Its per-layer read changes timing, so its PP/TG values
must not be used as performance results; no long-context GPU run is claimed.
An [optional DPP exact-refinement candidate](docs/GLM53-INDEX-REFINE-DPP.md)
reduces compiled permutes and registers while preserving the lane-zero
addition tree; device output equality and throughput remain unmeasured. A
frozen, locally checked `.157` component window can compare 24 raw
128K-boundary F32 dumps and 144 kernel timings in a position-balanced
OFF/ON order after fresh peer handover. Its score stride now matches the
131,200-capacity physical 128K+TG128 benchmark; no GPU run has started.
The [128K source work budget](docs/GLM53-INDEX-128K-WORK-BUDGET.md) counts
score-matrix traversals separately from exact-dot work, to guide the next
original-model diagnostic.
A [conditional exact-winner cutoff](docs/GLM53-EXACT-WINNER-BOUND.md) is
proved and toy-checked offline as a possible way to reduce over-refinement;
its extra pass and actual model benefit remain unmeasured.

The [Kyojin-style GLM matrix index scorer](docs/GLM53-INDEX-WMMA-BOUND.md#original-weight-full-logit-and-matched-157-result)
was tested on the original antirez GLM Q2 model with the same 16K physical
IDs in both binaries. All 129 full-F32 logit frontiers are byte-identical;
one matched .157 core run measures 258.441→268.623 prefill tokens/s (+3.94%)
and 11.824→11.890 decode tokens/s. This is one pair, so repeatability and
longer-context quality remain open; the option stays default OFF.

The [GLM exact-ID full-logit witness](docs/GLM53-QUALITY-BENCH.md) and
unchanged canonical core suite have now run the original antirez
GLM-5.3-Flash Q2 weights on `.157` at fixed 16K/TG128. A default-OFF
paired-IQ2 fast-exponential candidate reduces the compiled BN64 expert body
by 221 static instructions, but changes the first greedy token (785→7984).
Its one-shot prefill result is 262.600→263.199 tok/s (+0.228%) and decode
11.819→11.813 tok/s. Its task quality remains unassessed and it stays disabled;
the [quality audit](docs/GLM53-QUALITY-AUDIT.md) withdraws the earlier rejection
based only on greedy divergence and reopens the BF16/router/KDA candidates.
Both GPU windows closed with verified releases; no future
GPU admission is implied.
[Raw comparison and decision](docs/GLM53-ROUTED-FAST-SWIGLU.md).

A default-OFF GLM routed PREFILL candidate skips activation LDS writes for
complete 16-row expert tail tiles that the existing kernel already excludes
from WMMA. Matched gfx1151 builds keep the active IQ2/Q2 kernel instruction
count, VGPR and spill footprint; a numerical fixture is frozen but unrun.
No GPU speedup or quality claim follows from this static screen.
[Source proof and next numerical gate](docs/GLM53-ROUTED-PADDED-ACT.md).

An opt-in GLM sparse-PV experiment moves the softmax denominator calculation
from QK into PV, which already evaluates the score exponentials. The disabled
gfx1151 kernels remain instruction-identical; the candidate compiles without
spills and has a frozen numerical fixture, but has not run on a GPU or model.
[Local screen and next gate](docs/GLM53-PV-SUM-IN-PV.md).

A repeat of the exact saved GLM index-WMMA candidate binary reaches 259.881
prefill tokens/s at original 16K/TG128, versus 242.789 for the scalar parent,
with 128/128 greedy IDs equal. Its first run was 177.532 tokens/s with a
14.912-second host HIP transfer interval. The measured index stages improve,
but the whole-model gain is not stable across the two runs; the candidate
remains default OFF pending independent numerical and continuation checks.
[Same-binary repeat and limits](docs/GLM53-INDEX-WMMA-BOUND.md#same-binary-original-model-repeat).

The GLM 16K trace places a 14.912-second interval inside a first-chunk logits
HIP transfer call, while its device copy takes only 0.053 ms. A pinned-host
staging trial does not resolve the issue: 234.538 versus 242.789 prefill
tokens/s on the unchanged scalar path, with all 128 generated IDs matching.
The variant was rejected and active source restored.
[Trace and full comparison](docs/GLM53-PINNED-LOGITS.md).

An exact eight-wave GLM index-refinement candidate was tested against the
retained one-wave kernel on the same WMMA scores and threshold. It is 25.89%
slower at the 16K-shaped point and was rejected before a model run.
[Paired result](docs/GLM53-INDEX-REFINE-CTA.md).

An isolated bounded-WMMA refinement cap of 256 CTAs/query is now compiled
for source-level long-context screening. At 128K it schedules 72.43% fewer
refinement CTAs than the unchanged 1024 default, with identical row ownership
and F32 operations; GPU speed and model quality are still unmeasured.
[Geometry and test gates](docs/GLM53-INDEX-REFINE-CAP.md).
The separate default-OFF candidate diagnostic now distinguishes a `-Inf`
threshold from finite thresholds that still accept every score row; this
helps decide whether the smaller grid or a tighter error bound is worth a
model trial. [Diagnostic contract](docs/GLM53-INDEX-CANDIDATES.md).

The opt-in GLM matrix indexer now has an input-scaled exact-F32 refinement
trial. On .155 it restores all 2,048 synthetic top-512 orders and all 128
original-model output IDs, but the one instrumented 16K prefill is 177.532
tokens/s with several isolated stalls. No whole-model speedup is established;
the feature stays default OFF. A separate exact paired-query scalar trial is
19.01% slower at the 16K-shaped component and was rejected.
[Matrix trial and limits](docs/GLM53-INDEX-WMMA-BOUND.md),
[paired-query rejection](docs/GLM53-INDEX-PAIR2.md).

A GLM sparse-PV reciprocal trial cut 64 compiled full-division sequences to16,
but its original16K model run had no steady PV gain, a 5.385s PV outlier and
generated-ID divergence at token20. The candidate was rejected; active source
and benchmark are restored exactly. [Measured trial](docs/GLM53-PV-RECIPROCAL.md).

An earlier Kyojin shape-policy experiment routes only the original-Q8
K16384/M4096 prefill projection through LIE's existing F16 WMMA body. The
first .157 numerical fixture reported 42/136 FP64 tolerance flags and stopped
before model timing. The corrected, prefill-only candidate subsequently
completed a full original-model ABBA comparison and lost 1.347% PP at 16K,
so it remains OFF. [Trial and retained evidence](docs/GLM53-Q8-WIDE-F16.md).

A format-preserving IQ2 scale-reuse candidate is now default OFF: it caches
the original superblock's scale across four prefill stages. Matched gfx1151
compilation has no spills and leaves Q2 down assembly unchanged; numerical
GPU and model performance checks remain pending.
[Static screen and exact scope](docs/GLM53-IQ2-SCALE-REUSE.md).

A second shape-policy candidate retains the original Q8/I8 calculation and
stages four K blocks for the wide prefill projection. Its gfx1151 code object
has no spills; catalog and trace analysis put an upper bound of 4.05% on the
mixed kernel bucket containing this shape, so larger expert and sparse-PV
stages take priority. Numerical and same-host performance tests remain pending.
[Static screen and exact scope](docs/GLM53-Q8-WIDE-I8-BK4.md).

GLM's compact original-format IQ2/Q2 expert task lists now use a tighter C17
capacity bound. At the original16K/TG128 .155 diagnostic, paired IQ2 kernel
time falls 11.207–11.523→10.550s, while complete prefill remains within the
saved control interval (242.789 versus 238.569–255.230 tokens/s). All128
greedy IDs match. This is a retained component improvement without a proven
whole-model gain or .157 performance claim.
[Count probe, proof and measured limits](docs/GLM53-ROUTED-CAPACITY.md).

The Kyojin-inspired GLM DSA WMMA indexer remains default OFF. Selective
original-F32 rescoring restores all 128 generated IDs in an original-model
16K diagnostic, but measured whole prefill is slower than the saved controls.
[Measured result and quality limits](docs/GLM53-INDEX-WMMA.md).

The Kyojin-inspired GLM DSA four-query tile passed exact score comparison
but slowed the 16K-shaped kernel on .155; the active code is restored.
[Measurement and source analysis](docs/GLM53-INDEX-QUERY4.md).

The pinned Kyojin block-16 KDA inverse was ported and tested in isolation:
3.312→0.532 ms at the original 64-head/2048-token shape on .155. In a single
original16K GLM diagnostic, full prefill was 66.933 s versus the saved
64.193/68.676 s parents, and generation first differed at token19. The
candidate is retained as a patch; active source and benchmark binary are
restored exactly. Its follow-up DSA scalar query tile is measured above;
the matrix arithmetic and original F32 selection contract remain open.
[Measured transfer and limits](docs/GLM53-KDA-BLOCK16.md).

The Qwen attention next-value prefetch was tested in GLM sparse PV and
rejected: its original16K PV sum rose from 8.107/8.749 to 10.022 seconds,
with no complete-prefill benefit. Four GPU numerical cases passed and all128
model IDs matched the saved parent; unchanged stages also slowed, so the
whole-request loss has no single-cause attribution. Active source and bench
binary are restored exactly. [Bounded trial](docs/GLM53-PV-PREFETCH.md).

The GLM5.3-Flash sparse QK PREFILL kernel now uses contiguous 16-byte F16
tile transfers, chosen from a pinned Kyojin source and gfx1151 code-object
review. Its original-model 16K QK sum falls 8.17–8.32 to 3.89/3.12 s on
.155 and both continuations match all 128 saved parent IDs. Complete prefill
is mixed at 255.230/238.569 versus 245.550/243.900 tokens/s; decode is
unchanged and variable. This is a retained kernel gain, not a qualified
whole-model or .157 performance claim. Reactive work was not changed.
[Exact comparison and limits](docs/GLM53-QK-VECTOR.md).

Kyojin's small KDA input-consumer idea was also tested against the original
Q8_0 GLM model: pairing `F_A`/`G_A` saves 272 quantizer launches per16K
prefill but does not improve either complete run. The patch and both traces
are retained; the active positive query-pack binary is restored exactly.
[Two-run comparison and next KDA gate target](docs/GLM53-KDA-FA-GA-PAIR.md).

The next Kyojin sparse-PV output-split experiment reduces GPU register/LDS
use and passes four operator cases, but its original16K PV kernel is slower
(8.094→8.227 seconds) and complete prefill regresses. It is retained as a
reapplicable patch; the active query-pack source and binary are restored
exactly. [Measured limits and evidence](docs/GLM53-SPARSE-PV-SPLIT2.md).

GLM sparse PREFILL now reuses each scaled F16 query across its QK key tiles,
following the pinned Kyojin two-pass design while retaining LIE's original
GGUF model and C17 resource policy. Two identical original16K .155 runs improve
prefill from238.687 to245.550/243.900 tokens/s and preserve all128 parent
greedy IDs. Decode varies with unchanged code; full-logit/state quality and
canonical .157 performance remain open.
[Implementation and exact measured scope](docs/GLM53-LATENT-QUERY-PACK.md).

A Kyojin-inspired wider routed Q2 down tile improves its kernel by about9.3%
on two original16K .155 runs, but complete prefill is slower on both. The
active 48-tile build is restored exactly; the candidate patch, outputs and
verified traces remain available. Both new continuations match the immediate
parent's128 IDs, without independent model-quality qualification.
[Full raw comparison and decision](docs/GLM53-ROUTED-DOWN64.md).

GLM now has a default-OFF, PREFILL-only compensated F32 router matrix path.
On the unchanged original16K .155 diagnostic, prefill improves221.015→238.687
token/s (+7.996%) and336 router calls fall6.528→0.712s. Component output and
2,066 FP64 samples pass original tolerance, but whole-model output first
differs at generated token22. Decode code is unchanged; its observed timing
variation and model registration are not attributed to this change. Original
weight format, persistent state and public ABI remain unchanged. Quality,
.157 performance and longer contexts remain open.
[Exact comparison and evidence](docs/GLM53-ROUTER-MATRIX.md).

GLM's compensated BF16 matrix candidate raises the same original16K .155
prefill from197.706 to221.015 token/s (+11.789%); BF16 kernel time falls
13.031→1.674s. The complete job is98.899s versus119.888s. Decode is slower
at7.615 versus9.614 token/s, including a2.859s Q8 dispatch. Component tests
pass unchanged tolerances after correcting the long accumulation; model
output still diverges and whole-model quality remains open. The option is
default OFF, PREFILL-only, with original weights and no new persistent buffer.
[Full table, preserved failures and next targets](docs/GLM53-BF16-MATRIX.md).

The saved BF16 prefill route was also measured on `.157` with the original
GLM-5.3-Flash Q2 model, 131072 physical input IDs, C1, chunk2048, TG128
and cache off. In a four-request BAAB comparison, BF16 ON/OFF measured
388.179/345.377 prefill tokens/s (+12.393%); both ON samples exceeded both
OFF samples. Decode uses the same route and remained near 12.16 tokens/s.
All requests, independent review, artifact hashes and five-lease closure
passed. Generated IDs differed between arms, so task quality remains open.
[Exact measurements and limits](docs/GLM53-INCREMENTAL-TESTS.md).

GLM now has an experimental Kyojin chunk64 KDA path for PREFILL>=512,
with native fused recurrence and off-diagonal preparation. On the unchanged
original16K .155 diagnostic, prefill rises188.539→197.706 token/s and KDA
kernel time falls10.983→6.385s. Decode is9.614 versus9.686 token/s; complete
job time worsens106.146→119.888s, including slower model registration.
Output differs after12 matching IDs and operator tolerances remain exceeded.
The option defaults OFF; no quality or .157 performance qualification follows.
[Complete comparison, actual dispatch and next Kyojin transfers](docs/GLM53-KDA-CHUNK.md).

GLM mHC now has a separate DECODE-only BF16 projection with original F32
arithmetic. The new .155 original16K diagnostic completes at188.539 PP /
9.686 TG tokens/s and106.146 seconds, with all128 output IDs equal to the
immediate sparse parent. A mapped67.5MiB component test is byte-exact and
falls15.739→4.883ms. Earlier long dispatches make the whole TG gain unsuitable
for attribution to mHC alone; unprofiled .157 performance remains pending.
[Full comparison, actual dispatch and remaining KDA/BF16 work](docs/GLM53-HC-DECODE.md).

GLM sparse PREFILL now uses a bounded two-pass WMMA path while DECODE keeps
its existing kernels. Four new GPU cases pass, including a128K operator
frontier and split continuation. At T2048/position16K, the complete synthetic
DSA stage falls0.951→0.412 seconds with identical cache/pool/selection and no
output threshold exceedance. The original-model16K .155 diagnostic now improves
prefill117.84→178.20 tokens/s (+51.22%), but decode worsens9.45→5.62 tokens/s
with four long dispatches whose cause remains unproven. All durations are
retained. Independent quality and unprofiled .157 acceptance remain open.
[Phase policy, measured scope and next model point](docs/GLM53-SPARSE-PREFILL.md).

The first attention change following the Kyojin review now reuses owned
Qwen causal WMMA in GLM's initial dense window. On the unchanged instrumented
.155 2048→128 benchmark, prefill improves 169.898→255.774 tokens/s (+50.546%).
Four new GPU operator cases and focused native sanitizers pass. Decode stays
about 8.9 tokens/s; cold setup increases, so the complete job is slower.
Output matches the first 105 IDs; independent quality, sparse attention beyond
2048 and canonical .157 performance remain open. The opt-in gate stays in place.
[Full comparison, implementation and limits](docs/GLM53-DENSE-MHA.md).

The requested Kyojin source review identifies tiled dense/sparse attention,
wide dense projections and native HIP chunked KDA as the next Flash reuse
candidates. It distinguishes actual dispatch from README descriptions and
external EXL3/speculative benchmarks from retained LIE results.
[Source findings and bounded next implementation](docs/GLM53-KYOJIN-AUDIT.md).

GLM prefill now also connects Qwen's shape-selected Q8 F16/I8 WMMA, including
K128: all 417 dense calls execute the new path in the original model. Eight
new GPU operator cases and focused native sanitizer checks pass. On the same
instrumented .155 contract, Q8 kernels fall 2.095→0.954 seconds; complete
prefill falls 12.469→12.054 seconds (164.252→169.898 diagnostic tokens/s).
Other stage costs and the slower complete job are retained. Output diverges
after 18 matching tokens; independent quality and .157 performance remain open.
[Full comparison, actual dispatch and remaining costs](docs/GLM53-DENSE-Q8.md).

GLM's default-OFF prefill candidate now uses Qwen's main compact paired-IQ2
F16 WMMA/scaled-Q2 expert path, replacing its generic expert MMQ. A same-contract
.155 original-model trace lowers expert kernels4.517207→2.203182 seconds and
prefill19.605964→12.468642 seconds (earlier control16.669541). Actual dispatch
is verified. Five full fused GPU middle arrays match separate projections,
including original GLM dimensions; high-amplitude FP64 threshold failures remain
preserved, and the model continuation changes at token0. Quality and canonical
.157 performance remain unqualified. Decode still lacks the fused gate/up entry.
[Implementation, full comparison, numerical limits and Q4 clarification](docs/GLM53-ROUTED-PREFILL.md).

Full 2048 geometry now passes all 16 new-only .155 GPU stages: KDA 64 heads,
mHC/BF16 and the actual MMQ groups, including coupled IQ2/Q2 experts. The
sequence completes in 13.688869 seconds; native catalog/bounds checks also pass
with sanitizers. The complete optimized graph also executes one original-weight
2048→128 sequence on .155 with observed context4096 fit. Independent state,
quality, long-context fit and canonical .157 rates remain open.
[Actual full geometry coverage and limits](docs/GLM53-FULL-SHAPES.md).

A ROCm diagnostic confirmed all788 prefill/810-per-step projections but found
the parallel DSA selector missing from decode. That connection is now corrected:
on the same .155 instrumented2048→128 workload, decode falls33.923→13.687 seconds
and all128 output IDs remain identical. Its1408 selections fall19.891→0.046
seconds; original scoring and Qwen numerical bodies are unchanged. New-only
operator comparisons and focused native sanitizers pass. Prefill still needs
work on routed IQ2/Q2 matrices and DSA attention. These are .155 diagnostics;
canonical .157 comparative performance and independent quality remain open.
[Decode correction, graph and limits](docs/GLM53-DECODE-INDEX.md),
[retained initial runtime audit](docs/GLM53-RUNTIME-ATTRIBUTION.md).

This branch integrates the original antirez GLM5.3-Flash model from the
retained Q2 checkpoint. The owned C17 session generates a correct first response
through all45 original-weight GPU layers on .155 and completes the existing
shared-core benchmark on .157. The preceding optimized graph passed its prepared
operator comparisons; the new compact prefill has the numerical limits above.
Complete-model state, quality, long-context fit and canonical speed remain open.

LIE owns GGUF binding, glm4 byte-BPE tokenization, model/session state, reactive
scheduling and publication. Private HIP numerical ports reuse the selected
Qwen numerical-library vector and matrix bodies for GLM's original
IQ2_XXS/Q2_K/Q4_K/Q8_0 roles. The Q4_K calls are GLM KDA Q/K, not
Qwen Q2 AR experts. The original Flash KDA/DSA,
mHC, router, clamp and ordered expert sums remain model-specific.
[Functional integration](docs/GLM53-FIRST-GENERATION.md),
[contracts](docs/GLM53-CONTRACT.md),
[numerical provenance](THIRD_PARTY_GLM.md).

The default-OFF batch/scoped candidate evaluates up to2048-token blocks
layer-wise, reuses packed gate/up and compatible Q/K inputs, prepares one device
expert map per MoE layer and removes intermediate decode route transfers.
BF16 mHC/indexer and the F32 router retain their original F32 arithmetic;
Q8 K128 prefill now uses the selected F16 WMMA route. KDA shares one causal
recurrent frontier; DSA retains pool4,
F16 latent/pool, causal selectors and ordered attention. C17 FIFO dependency
scheduling drains before finite/fault/cancellation-checked publication.
Callbacks, concurrency and C1 throughput remain separate measured hypotheses.

Actual .155 comparisons now pass in all nine prepared modes. The31-case MMQ
result is retained; only the eight previously unrun modes execute in the latest
39.334653-second serial sequence:

| Component | Passed prepared coverage |
|---|---|
| MMQ |31 matrix/group/head/live-map cases |
| KDA prefill | Nine whole/split/warm-state cases |
| DSA state / selector |15 state cases and19 selector cases |
| Decode low-rank / heads / experts | Four K128, eight64-head and seven coupled routing cases |
| mHC/BF16 / direct prefill | Eight compositions plus16 projections, and36 direct trials |

Original full GPU arrays, states or packed outputs match their corresponding
controls. Independent references retain their exact scoped limitations: some
dots depend on packed activations, and the KDA2048-token case has one head.
Synthetic experts and1M selectors do not establish original-model fit or
context serving. Large byte/assertion counters are not task-quality samples.
CPU peak is86°C; every child/runner/closure exits0, and all owned groups retire.
The original .155 lease is free, global KFD empty and all four peers notified.
No original model, new build directory, .157 workload or benchmark is used in
these comparisons.
[Actual operator results and remaining gates](docs/GLM53-OPERATORS-GPU-QUALIFICATION.md),
[retained MMQ result](docs/GLM53-MMQ-GPU-QUALIFICATION.md),
[candidate inventory](docs/GLM53-OPTIMIZED-VALIDATION.md).

Native controls separately verify all810 projection identities/phase entries,
mixed prefill/decode bindings, atomic context refusal, map overlap rejection
and final cancellation publication. Their saved sanitizer results are retained;
CPU fixtures do not qualify original-model GPU state or arithmetic.
[Projection coverage](docs/GLM53-PROJECTION-COVERAGE.md),
[map lifetime](docs/GLM53-VECTOR-MAP-LIFETIME.md),
[implementation](docs/GLM53-BATCH-PREFILL.md).

GLM uses the existing synapse-lie-bench; no separate benchmark tool is added.
The latest completed partial-graph .157 sample remains PP8.885479445 /
TG3.775221353 tokens/s on2048 physical input tokens, context4096, chunk2048,
C1/greedy/Low/cacheoff, TG128, zero warmups and one repetition. This predates the
complete optimized batch graph. Its128 output IDs match the newer Qwen-path
control, while the continuation differs from the original F32 control.
Original stored formats are unchanged; Q8_1 activation packing still requires
independent full-model quality acceptance. The separate408-byte ROCr
LeakSanitizer failure remains preserved and unsuppressed.
[Original benchmark evidence and graphs](docs/GLM53-LIE-BENCH.md).

The opt-in four-wave GLM sparse-PV prefill trial adapts Kyojin's CTA geometry
while retaining LIE's original latent format and 64-head value sharing.
Its original-Q2 16K ABBA measured 468.030→481.909 PP tok/s (+2.965%) and
flat ordinary AR TG; the explicit prefill profile selects it while the generic
default remains OFF. [Result and limits](docs/GLM53-PV-4WAVE.md).

Remaining gates are persistent mixed-phase
GPU state and cancellation/fault retirement, independent original-model quality,
fit and unchanged canonical performance after fresh admission. GLM HTTP/tools,
constrained templates, prefix transfer, MTP, vision and multisequence serving
remain absent or deferred. General LIE server support does not qualify them.
[Current requirement audit](docs/GLM53-Q2-REUSE-AUDIT.md),
[reuse roadmap](docs/GLM53-Q2-REUSE.md).

Reference order is LIE/Qwen, then Gufo including its DeepSeek antirez port,
then kyuz0/ds4 `main-gfx1151`. The target is exclusively GLM5.3-Flash;
ordinary GLM models are outside this integration.

The Q2 history below is reference evidence, not GLM execution evidence.

The four-row Q2 down model candidate now has explicit non-prefill dispatch;
prefill, including one-token tails, retains its prior implementation.
After the owner restores performance/120 W, its unchanged original128K trial
completes at1337.972303 prefill /26.101627 decode token/s, with all four
replies exact. Compared with retained HC1337.119965 /25.914406, this observes
+0.064% PP /+0.722% TG. The earlier balanced85 W observation remains separate.
Mode and fan curves verify before/after; inherited quality and sustained TG128
remain open. The1500PP/30TG goal is not met.
The first trial's power-outage failure is preserved. Coordination is now
persistent and boot-qualified; ComfyUI remains stopped with owner approval.
[Phase selection](docs/Q2-PHASE-DISPATCH.md),
[recovered trial and power diagnosis](docs/Q2-DECODE-DOWN-ROWS.md),
[measured PP/TG graph](docs/figures/q2-decode-down-rows-native128-performance.png).

A new [scalar Q2_K down candidate](docs/Q2-DECODE-DOWN-ROWS.md) reduces its
complete quantizer/projection component time6.96%, with no new quantization.
Independent operator checks pass; small byte differences remain. It is retained
for composition after the small positive decode observation; this is not
independent task-quality acceptance or a sustained-decode measurement.

A private [IQ2 decode codebook-LDS component](docs/Q2-IQ2-DECODE-LDS.md)
passes 906 exact output comparisons and 1359 independent checks on .157.
Four of five component pairs improve, with variable timing; all five rounds
are reported. It has no model dispatch or measured model token-rate gain.

The subsequent down/SiLU fusion passes its exact component checks but adds
no measured model gain:1332.307970 PP /25.595276 TG versus the retained
isolated up/mix1337.119965 /25.914406. Keep the up/mix candidate.
[Latest comparison](docs/Q2-HC-DOWN-SILU.md),
[phase-specific dispatch](docs/Q2-PHASE-DISPATCH.md).

The prefill-only [Q8/SSM BK4 trial](docs/Q2-SSM-BK4.md) also passes numerical
checks but increases component latency47.66%; production dispatch is unchanged.

The latest phase-specific HC candidate keeps the original common backend
instructions while compiling its scalar kernel separately. The unchanged
original128K .157 trial measures1337.119965 prefill /25.914406 decode token/s,
versus saved1310.874605 /25.344213 (+2.002% /+2.250% observed). All four
responses match. This is one observation with eight decode calls, not
sustained TG128 or inherited task-quality qualification. The prefill rate
change is not attributed to the scalar fusion. [New PP/TG graph](docs/figures/q2-hc-native128-isolated.png).

The [quality-preserving performance audit](docs/Q2-QUALITY-PRESERVING-STATUS.md)
separates exact individual changes from the retained faster lineage, whose
intermediate-precision changes still need task-quality qualification.
The HC model comparisons below have a newly identified build-mode confound:
the saved controls use RelWithDebInfo, while the initial HC binaries use
Release. Observed rates and exact replays remain recorded, but do not isolate
the fusion's performance contribution. The matching candidate now completes
the original130925-token/eight-output input:1335.26 PP versus1310.87 (+1.86%),
but24.83 TG versus25.34 (-2.05%), with all four replies exact. No overall
promotion or goal closure; no saved control is rebuilt or rerun.
[Previous three-build graph](docs/figures/q2-hc-native128.png).

The private [scalar HC up/mix fusion](docs/Q2-HC-SCALAR-UP-MIX.md) preserves
original F16 weights and F32 arithmetic. On the original fixed2048/tg128
model comparison, decode rises25.1241 to26.2471 token/s (+4.47%), with all21
parent token/logit files exact. Prefill measures1571.38 versus saved1587.89
(-1.04%); both binaries remain. On the original native32K/eight-output case,
decode reaches26.8256 token/s versus saved26.2505/26.2537 (+2.18–2.19%),
with all four original responses exact. Prefill1419.14 is0.26–0.52% below the
same-sequence saved controls. These initial Release observations remain
separate from the matching-build128K result above; sustained TG128 remains open.

A private [native Q8 SSM wave assignment](docs/Q2-SSM-WAVE-BALANCE.md)
passes72 exact output pairs and144 independent numerical checks on .157, but
complete-operator latency grows15.42%. Keep the retained provider; this
experiment contributes no model throughput gain.

The owner now prioritizes [prefill and decode through 128K](docs/Q2-DECODE-128K.md).
The active target is C1 AR30 token/s and complete prefill1500 token/s through
the unchanged130925-token input. Focused32K and complete original128K API
profiles completed on the saved native server/client binaries. The128K trace
shows48 score/mark query slices and12 attention kernels per scored chunk;
invalid device timestamps prevent kernel-time attribution. Instrumented rates
cannot replace the saved throughput references.
The [four-query indexer scoring trial](docs/Q2-REMAINING-WORK.md) has exact
score/mask output but regresses component time2.15x at32K and4.09x at128K;
it is not integrated. Routed-expert work remains the leading prefill target.
The [Halogen transfer audit](docs/Q2-HALOGEN-TRANSFER.md) checks public
performance clues against LIE's saved routing. Its private 256-token IQ2
weight-reuse probe is numerically exact, but the .157 GPU component regresses
by2.4–3.7% on three saved routing layers. The retained128/64-token path stays
active; no model inference or LIE throughput gain is claimed for this probe.
The [private dense-Q5 decode gate](docs/Q2-DENSE-DECODE-FEASIBILITY.md) cuts
synthetic one-token component time21–35%. A decode-only in-memory overlay is
prepared with original Q8 retained for prefill, but the original antirez Q2
GGUF contains no Q5 tensors. Its exact2048 original-model `shared-down` trial
shows only+0.0975% direct decode rate with7.7198% final-logit RMS change.
Reject this lossy overlay and keep the native Q8 path. No native32K C1 or
long-prefill gain is established. [Paired result](config/q2-q5-model-shared-down-results.json).
An independent [lossless IQ2 stage-pair layout probe](docs/Q2-IQ2-STAGE-LAYOUT.md)
passes local byte, static ISA and .157 GPU numerical checks. Its saved-routing
gate/up time is flat or slower, so production dispatch remains unchanged and
no full-model gain is claimed.
The [completed diagnostic](docs/Q2-LONG-PROFILE.md) finds invalid zero device
timestamps but usable CPU API intervals:45–70ms prefill gaps before PLE uploads,
and only0.092–0.097ms between warm C1 completions and subsequent submissions.
A [BF16 row-sized reader trial](docs/Q2-PLE-ROW-BYTES.md) now completes the
original nine requests through32K: PP1402.245716→1440.767919 (+2.747%) at32K,
with mixed shorter-prefix results and all replies exact. Only the private
BF16/160 descriptor changes, reading320-byte rows. Debug42/ASan42 pass; six
model commands0 and12 artifacts collect before release91b98645. The saved
candidate also completes64K/128K without rebuild or control rerun:
PP1369.779064/1296.437473 regress1.343%/1.101% against saved references.
All long replies match, eight commands0 and20 artifacts collect before
release570f32f1. Preserve the negative candidate and its
[complete PP/TG graph](docs/figures/q2-ple-row-bytes/pp-tg.png); the retained
provider and graph remain unchanged.
This track resumed with a compact scalar Q8 trial on .157: shared-down time
improves2.30%, the large projections stay unchanged and gate/up worsens3.06%.
All GPU output pairs are exact; a host-oracle boundary bug is diagnosed and
fixed with40 Debug/40 sanitizer checks. This is an isolated component result,
not a new model throughput gain. The provider remains unchanged. Core's own
campaign deferral does not pause Q2.
The [bounded prefill selector grid](docs/Q2-SELECT-LIVE-GRID.md) passes62 exact
score/mask pairs and62 independent checks, but the original native full-prefill
trial shows no retained model gain: roughly−0.6% to+1.1% through16K and−10.7%
at32K with different observed GPU clocks. All nine replies match. The previous
provider remains the reference; no additional reactive decode gain is claimed.
The [last HC-down attempt](docs/Q2-HC-DOWN-DIRECT-WEIGHT.md) completed slower,
and the fixed-point parity objective is paused. Saved inputs, controls and benchmark boundaries
remain unchanged. The [SSM resident component](docs/Q2-SSM-RESIDENT.md) is
numerically exact but71.08% slower; it is not promoted or run as a model.

The [HC-up short-chain model](docs/Q2-HC-UP-SHORT-CHAIN.md) measures
1589.732497 PP / 25.15389128 TG: only +0.115811% PP against retained1587.893545,
with overlapping observed ranges. Generated tokens remain exact; eight PP
logits arrays change. Preserve this marginal candidate without promotion.
All model commands pass and GPU work is collected/released. The retained
performance default and fixed UD reference remain unchanged.

The [whole640 integrated chain](docs/Q2-IQ2-WHOLE640.md) now completes its
original2048/TG128 trial:1576.766972 PP, −0.700713% against retained1587.893545,
with all21 parent model files exact. The mixed component is11.08% slower.
Keep the existing performance default; all173 artifacts and the negative
candidate are preserved. GPU work is collected and released.

The preceding [whole640 producer/packing trials](docs/Q2-IQ2-WHOLE640.md)
each passed104 exact output comparisons. Their mixed isolated LDS timings
motivated the complete-chain/model trial above; all earlier samples remain
preserved alongside its result.

[Updated Q2 prefill and decode graph](docs/figures/q2-full-prefill128/pp-tg.png):
the saved exact-2K/TG128 reference appears separately from the complete 4K–128K
prefills and their original eight-token replies. The long-context TG128 curve
is not measured by those replies. [Values and conditions](docs/Q2-FULL-PREFILL128.md).

The [complete prefill through128K](docs/Q2-FULL-PREFILL128.md) now measures
Q2 **1310.875 token/s** versus saved UD **1253.556**, using exactly130925 saved
input tokens, zero cached tokens and64 prefill calls. All eight historical prefix
inputs are retained, including both8K attempts.64K/128K completed in separate
cooled sessions after a preserved thermal interruption; these observations do
not establish sustained thermals, statistical parity or independent quality.
The earlier continuation-only launch was stopped after the owner corrected its scope.

The retained [fixed comparison](docs/Q2-IQ2-FIXED-BOUNDS.md) measures Q2 prefill
at **1587.893545 token/s**, versus the initial **1443.672867** and the unchanged
UD target of **1685.777092**. The original physical input, direct-executor timer,
capacity 9216 and saved controls remain authoritative. These observations do
not establish whole-curve parity or independent model quality.

The latest [256K campaign](docs/Q2-CURVE256.md) is **not admissible for
historical improvement or parity**. Its design incorrectly treated 256K as a
cached prefix plus continuation and output, raising capacity to 266240 at every
point and changing sparse attention dispatch. Completing 20 measurements and
48 requests did not complete the requested comparable curve. All raw evidence
is preserved; its lower UD rates do not replace the historical references.
The [preservation audit](config/q2-comparison-recovery-audit.json) verifies the
retained source, original harness, inputs, results and graphs.

The separate [attention-capacity draft](docs/Q2-ATTENTION-CAPACITY.md) has local
compilation and host-test evidence only. Its synthetic GPU fixture has neither
admission nor a run and is not scheduled. New performance work remains limited
to new Q2 candidates under the frozen fixed comparison, using saved controls.
The [attempted continuation curve](docs/Q2-CURVE128.md) is retired after the scope correction.

The [down null-contract trial](docs/Q2-DOWN-FIXED-CONTRACT.md) completes at 1586.586480 PP / 25.16050717 TG; 132 operator pairs and 21 parent model files are exact. Component time improves 0.69–1.98%, but no whole-model gain is observed. Retain 1587.893545 PP and preserve the marginal candidate. The owner also requests a parallel curve through 256K while fixed-point parity remains the optimization priority.

The [down null-contract candidate](docs/Q2-DOWN-FIXED-CONTRACT.md) specializes the actual null arguments and aligned half-output route. All 164 parent bodies are unchanged; three private kernels reduce VGPR use. New .157 host 37+37 checks pass. One new component and one unchanged model comparison are prepared; retain 1587.893545 PP until measured evidence.

The [fixed down model trial](docs/Q2-DOWN-FIXED-BOUNDS.md) measures 1584.926383 PP /25.18297866 TG, −0.186862% PP versus retained 1587.893545. All132 operator pairs and21 parent model files are exact; keep the parent. All samples, prefill durations and graphs are preserved. `.157` is released. The next local draft removes unused down-output arguments and reduces registers; no runtime gain is claimed.

The [fixed Q2 down candidate](docs/Q2-DOWN-FIXED-BOUNDS.md) is prepared from retained 1587.893545 PP. Three guarded m2560/k640 kernels remove 23–36% static instructions; .157 host 37+37 checks pass. Numerical component and original-model results are pending.

The [HC raw-Q8 model trial](docs/Q2-HC-INJECT-RAW-Q8.md) completes at 1583.808188 PP / 25.10789589 TG, −0.257282% PP versus the retained 1587.893545 parent. Token histories match; eight logit files change. Keep the parent. All new and saved samples, logits and the negative result are preserved; `.157` is released. The next local down-kernel draft removes 23–36% static instructions, with runtime benefit still untested.

The [HC raw-Q8 injection trial](docs/Q2-HC-INJECT-RAW-Q8.md) now integrates the already measured component with a guarded 20 MiB borrow from existing expert scratch. Host 37+37 checks pass on `.157`; saved parent and component device bodies are unchanged. One new original-model measurement is prepared. Retain 1587.893545 PP against fixed UD 1685.777092; no speedup is claimed yet.

The [fixed IQ2 bounds model](docs/Q2-IQ2-FIXED-BOUNDS.md) completes at
1587.893545 PP/25.12414406 TG: nominal+0.163032% PP versus saved1585.308983,
with overlapping ranges. Retain the marginal private candidate;113 component
pairs/21 parent model files are exact. The unchanged fixed UD1685.777092 target
still needs6.164365% PP. Host36+36 and13 primary exits pass,37 artifacts collect
before11:36:23UTC/56ab4a49 release. All16 samples/70 operator timings and graphs
remain; no controls/full curve/Q4 rerun. Next target actual IQ2 lane exchanges.

The [fixed IQ2 gate/up bounds candidate](docs/Q2-IQ2-FIXED-BOUNDS.md) is
host-qualified36+36 on .157,160 fixture hashes/six manifests frozen. It removes
26–29% static instructions in two private m640/k2560 kernels without increasing
VGPR/LDS; all162 original bodies stay exact. GPU qualification/model measurement
are pending; retain1585.308983 PP versus fixed UD1685.777092.

The [IQ2 sign-arithmetic model trial](docs/Q2-IQ2-HALF-SIGN-ARITHMETIC.md)
completes on .157 at1582.080007 PP/25.15197322 TG,−0.203681% PP versus saved1585.
All32768 sign/code pairs,101 component outputs and21 parent model files are
exact; the extra integer work gives no model gain. Keep1585.308983 PP.
Host36+36/model/component commands pass;39 artifacts collect before11:21:43UTC
release40974980. All16 model samples and70 operator timings remain; the early
collection snapshot/error is preserved without a model rerun or remote cleanup.

The [IQ2 half-byte sign candidate](docs/Q2-IQ2-HALF-SIGN-ARITHMETIC.md) is
prepared and host-qualified on .157:36+36 checks pass,153 fixture hashes and
1028 provider files freeze. All162 original ISA bodies stay exact; two private
bodies remove four sign loads but add11 static instructions with unchanged
VGPR/LDS and no spills. No new GPU/model rate yet; retain1585.308983 PP against
fixed UD1685.777092 and the unchanged exact2048/tg128 comparison.

The [ordinary RMS model retry](docs/Q2-HC-RMS-OWNER-MODEL-RESULTS.md) completes
on .157:1584.244040 PP/25.16964571 TG,−0.067176% PP versus the saved parent,
with overlapping sample ranges and21/21 complete model files exact. Keep the
previous1585.308983 PP best; fixed Q2/UD and component are reused. Host36+36 and
model commands pass, all results collect before10:44:44UTC/6b3c8f27 release.
All16 new/saved samples and graphs remain; full-curve parity is unmet. Earlier
preparation and pending entries below describe historical stages.

The [RMS owner component](docs/Q2-HC-RMS-OWNER-RESULTS.md) completes on .157:120/120 whole outputs exact; ordinary cycle time−1.682111%, MoE+0.260699% with overlapping ranges. All28 HIP times are invalid zero; complete-cycle wall samples/graphs remain. Host36+36 and all nine host/component command exits pass. Seven host/four component artifacts collect before10:17:30UTC/27506424 release,1388 identities/1111 groups retired, original leases/KFD/model stats revalidated; Core informed. A new ordinary-only provider is prepared with163 exact numerical bodies,1028 files and unchanged MoE/decode/persistent memory. Model execution remains pending; keep1585.308983 PP/25.16079073 TG versus fixed UD1685.777092.

The RMS-owner runtime is now component-only and host-qualified on .157:36/36 Debug and36/36 ASan/UBSan pass,140 fixtures/eight manifests frozen against the unchanged1027-file parent. GPU admission/38-case qualification remain pending; no new model rate. [Plan](config/q2-hc-norm-owner-plan.json).

The [four-owner RMS fixture](docs/Q2-HC-RMS-OWNER-PREPARATION.md) is prepared:
38 whole cases/120 output records/28 timings, including ordinary/MoE, absent
outputs and misaligned experts. Host syntax/device compilation exit0 and all
164 numerical bodies/resources match the private probe;1027 parent files
remain unchanged. GPU numerical/performance qualification and remote wiring
remain pending. There is no new model rate or admission.

The [HC reuse component](docs/Q2-HC-INJECTION-REUSE-RESULTS.md) completes on `.157`:
raw/raw-Q8/deferred complete-cycle wall changes+0.225%/−0.211%/+0.602% time.
Preserve the marginal Q8 observation; no robust improvement or model rate is
established. All200 output records are safe;140 exact,60 injection differences
with maximum absolute error4.768e−7. Original ISA product order differs from
the private draft. Actual exits[0,0,1] retain all timings and124 collected
artifacts; all42 HIP durations are invalid zero. Host35+35 passes. Release
06:15:12UTC/dcb9d12a retires1377 identities/1102 groups, empty KFD and unchanged
free original leases/model stats; Core is informed. Keep1585.308983 PP
/25.16079073 TG against fixed UD1685.777092 PP; the76.991736ms gap remains.
Next qualify four-owner RMS. Earlier pending/blocker entries below are historical.

The [Q2 network blocked audit](docs/Q2-NETWORK-BLOCKED.md) revalidates SSH255
before connection at05:32:30UTC across three consecutive goal turns. The next
HC execution requires `.157` connectivity; no remote job/lease/window starts.
Checkpoint661a6e0e preparation and fixed1585.308983 versus1685.777092 PP remain.

The [HC qualification preparation](docs/Q2-HC-QUALIFICATION-PREPARATION.md)
now includes the full-output/timer analyzer and component-only freeze/admit/phase
tools. Ten parser/phase regression methods await fresh35+35 host checks on `.157`;
syntax/source checks alone pass. The third handover SSH attempt fails255 before
connection, with no remote job or reservation. Retain1585.308983 PP; fixed UD
1685.777092 still needs76.991736ms. HC input reuse is first, four-owner RMS second,
whole640 producer/packing third; none has a new runtime performance result.

The [new fixed-target candidates](docs/Q2-HC-TARGET-CANDIDATES.md) have a complete
HC injection-reuse fixture:42 cases/200 outputs/42 timings, current host/device
compilation and165-body static checks pass. A second four-owner RMS draft lowers
VGPR84→65 in both active combine kernels with one extra barrier/16 LDS bytes;
162 production bodies remain exact. Neither has a GPU speed result. The new
remote preflight fails before connection (SSH255, No route to host); no test,
model, lease or reservation starts. Keep1585.308983 PP /25.16079073 TG against
fixed UD1685.777092. Full curve/Q4 remain deferred; no controls rerun.

The next [Q2 HC draft](docs/Q2-HC-INJECTION-REUSE-DRAFT.md) reuses normalized
mix inputs and stages4096 coefficient bytes once in existing dead LDS. Relative
to the first private reuse draft, raw/deferred instructions fall5234→4761 and
5610→5148, with242VGPR/24576LDS/26barriers unchanged and no private scratch.
All162 production bodies remain exact. This is static evidence only: no new
GPU run, provider integration or performance increment. Retained1585.308983 PP
still needs6.337447% to reach fixed UD1685.777092. Next prepare a complete guarded
mix/injection cycle; whole640 producer/packing remains the larger redesign.

The [Q2 down trial](docs/Q2-DOWN-REGISTER-PALETTE.md) completes at
1579.532131 PP /25.17055431 TG, nominal-0.364399% PP against saved1585.
All123 component pairs/21 parent model files are exact, but70 zero HIP timings
are rejected. The unchanged original model wall timer supplies the valid
comparison. Keep1585.308983 /25.16079073; next prioritize HC input reuse.
Host34+34 and focused registry CTest1/1 pass;13 primary exits0/37 artifacts
verify. `.157` releases04:27:46UTC/e64145d6. No cleanup or control rerun occurs.

`.157` reconnects04:09UTC; original Core CPU lease/closure, empty KFD and
previous GPU-release registry event revalidate. Fresh down host34+34 passes
04:10:50UTC, all six exits0/seven artifacts verify. The new r2 plan freezes
122 fixtures/13 manifests and1028 provider files; both staging capsules verify.
GPU component/model are pending fresh admission. Earlier outage evidence stays
intact; no new performance or independent-quality result is claimed.

The [fixed-point priorities](docs/Q2-TARGET-PRIORITIES.md) now have an isolated
Q2 down register-palette provider and a second HC mix/injection compiler probe.
The down fixture covers123 full-output pairs/70 timing samples; historical
host33+33 passes on `.157`, but new phase changes require fresh34+34. HC reuse
keeps producer242VGPR/24576LDS/0private and moves injection dots into the
existing normalized-input read; its producer instructions/SGPRs increase.
Neither has a GPU speed result. `.157` SSH remains unreachable; failed connects
started no window or GPU work. Keep1585.308983 PP /25.16079073 TG against
UD1685.777092. No qualified controls, full curve or Q4 are rerun.

The [IQ2 register-stage trial](docs/Q2-IQ2-REGISTER-STAGE.md) completes at
**1575.134325 PP /25.21702868 TG**, nominal-0.641809% PP versus saved1585.
All96 component pairs/21 parent files are exact, but the small component
improvements do not survive the original model benchmark. Keep1585.308983
/25.16079073 against fixed UD1685.777092; required PP increase6.337447%.
Host33+33 passes,13 runtime exits are0 and37 artifacts verify. The .157
window is released at03:31:16UTC (57b67078), without cleanup or control reruns.

The next [Q2-down register-stage drafts](docs/Q2-DOWN-REGISTER-STAGE-DRAFT.md)
address the active128-output/48-token geometry. Local compiler probes reduce
LDS18560→8320 bytes but increase VGPR96→102 and instructions2641→2699 for
the palette variant. No spills;162 production bodies remain exact. These are
unqualified source/ISA probes, with no GPU test or speed claim. Next isolate
this path and HC normalized-input reuse; full curve/Q4 remain deferred.

The IQ2 tail16 trial completes at **1561.419263 PP / 25.16419202 TG**,
1.506944% below retained1585 in prefill. All 96 component pairs, 21 parent
model files and nine internal replays are exact; the 192 recorded maps match
the captured routes. Keep1585.308983 / 25.16079073. Host33+33 passes and all
37 artifacts verify. Complete samples and graphs are saved; .157 is released
at02:57:24UTC (b7da267d), without cleanup. The fixed UD gap remains6.337447%.
[Results and unchanged comparison](docs/Q2-IQ2-TAIL16.md).

Current fixed-input routing diagnosis completes on .157 with96 exact count
arrays, unchanged full prefill logits/first16 tokens, and no GPU build.9016 of
12753 IQ2 tails (70.697%) contain at most16 rows. Next test the existing BN16
path on those tails: saved ISA has86 vs104 VGPR and11392 vs17536 LDS bytes.
This is a measured workload and static opportunity, not a measured speedup.
Best1585.308983 PP /25.16079073 TG and fixed UD remain unchanged. The failed
first supervision attempt is retained; corrected host32+32 passes. .157 is
released at02:29:27UTC (5f4d8c13), with no job or reservation remaining.
[Routing results and next candidate](docs/Q2-CURRENT-ROUTING.md).

Routing r1 is retained as an orchestration failure: GDB launched an owned
child in a separate process group, rejected by the original group-only check.
Release02:23:11UTC/c90966bb confirms empty KFD and free unchanged leases.
The diagnostic-only correction recognizes groups within its private session,
pins identities with pidfd for shutdown and still rejects foreign sessions.
New .157 host32+32 includes real GDB under the supervisor and all passes.
No inference or speed improvement is established by these host checks.

Saved1585 routing diagnosis is prepared with the original fixed2048 prompt,
without rebuilding the qualified executable. Host32+32 and seven GDB child
lifecycle cases per build pass on .157. Diagnostic times are ineligible for
performance comparisons. GPU execution still requires fresh admission.
[Plan](config/q2-current-routing-plan.json).

The [IQ2 four-wave experiment](docs/Q2-IQ2-FOUR-WAVE.md) completes at
1572.745422 PP / 25.16571902 TG, -0.792499% PP against retained1585.308983.
All 96 component pairs and 21 parent model files are exact. Keep the saved
1585.308983 / 25.16079073 provider. The positive 512-expert component uses
only BN64 tiles; the real model mixes BN128 and BN64. The next expert work
prioritizes the real route distribution. Host31+31 passes, all 37 artifacts
verify and .157 is released. The fixed UD point still requires 6.337447% PP.

The [SSM channel-predicate experiment](docs/Q2-SSM-CHANNEL-BOUNDS.md) completes
at1584.785508 PP /25.15417889 TG, nominal-0.033020%/-0.026278% versus retained
1585.308983 /25.16079073 with overlapping ranges. Thirty component pairs,
60 FP64 checks,21 parent model files and nine internal replays pass. Keep the
1585 parent; the new source demonstrates no model speedup. All13 runtime
commands exit0/37 artifacts verify, and .157 is released. Complete samples
and graphs are saved; full-curve parity remains open. Earlier entries below
retain their preparation-time state.

The new [SSM channel-partition candidate](docs/Q2-SSM-CHANNEL-BOUNDS.md)
exposes two equivalent block-uniform predicates on the retained1585 provider.
Local static instructions fall3864→3825;161 other kernel bodies and resources
remain exact. No GPU/model result exists for this candidate, and .157 remains
released. Best measured Q2 stays1585.308983 /25.16079073. The
[compressed expert cache](docs/Q2-COMPRESSED-CACHE.md) already uses original
antirez/ds4's bounded compressed-slot design; it needs no225GiB expansion.

The [GPU counter calibration](docs/Q2-COUNTER-CALIBRATION.md) now completes:
SQ_WAVES_sum reports the exact512 waves on all20 observations, alone and with
GRBM_COUNT. FETCH_SIZE reports about128MiB for256MiB of verified reads and is
excluded from bandwidth diagnosis. All50 output/guard checks pass; CSV/JSON
agree,12 primary commands exit0 and26 artifacts verify. The failed first
compiler attempt is retained. .157 is released; the unchanged model result
remains1585.308983 PP /25.16079073 TG. Pending entries below are historical.

The [small counter calibration](docs/Q2-COUNTER-CALIBRATION.md) now has a
standalone wave32/256MiB-read fixture and a bounded three-pass profiler route.
Fresh .157 host31+31 tests pass and105 fixture identities are frozen.
GPU calibration is pending; no model or throughput comparison is rerun.

The [retained Q2 counter audit](docs/Q2-RETAINED-COUNTERS.md) identifies64
installed gfx1151 metrics and verifies missing newer stall counters. Official
GL2C/SQ fixes require a small calibration before their counts guide optimization;
their published failures are not established on this40-CU target. This is
read-only preparation, with no new GPU run or throughput result. Retain
1585.308983 PP /25.16079073 TG and the unchanged fixedQ2/UD comparisons.

The [compact-LDS SSM measurement](docs/Q2-SSM-COMPACT-LDS.md) completes at
1555.078658 PP /25.13403225 TG, losing1.906904% PP against retained1585.
All30 component pairs/60 FP64 checks and both21-file parent comparisons pass.
Lower shared memory permits a theoretical1→2 blocks but increases component
time10.364322%. Preserve the experiment and keep1585.308983/25.16079073.
Seven new exits0/30 new artifacts verify; host30+30 and all controls are reused.
Full samples/charts are saved and .157 is released without cleanup.

The corrected [compressed expert cache](docs/Q2-COMPRESSED-CACHE.md) implements
the original antirez/ds4 slot mechanism and completes its .157 measurement:
1576.007692 PP /24.32799080 TG, or -0.586718%/-3.309912% against retained
1585.308983/25.16079073. All21 parent files remain exact. Its32GiB budget
replaces expert allocations; known allocation savings are1.852607GiB after
dynamic IDs and persistent upload buffers, before CPU metadata/runtime costs.
The first2048-token warmup is171.307127 PP and remains visible in all exports.
Host30+30 and component checks pass;13 primary exits0/37 artifacts verify.
The preliminary host adds seven preserved artifacts. Keep the resident1585
performance base and retain the compressed experiment for capacity work.
.157 is released without cleanup. The FP16 mirror below is separate.

The owner clarifies the cache reference as **antirez/ds4**, not its Gufo port.
The initial FP16 expert-mirror experiment completes but loses5.565692% PP
against retained1585; all21 parent files stay exact. Thirteen runtime exits0
and37 artifacts verify; .157 is released without cleanup. This experiment
does not satisfy the requested compressed slot-cache mechanism. Official
antirez/ds4 source is independently fetched at0aaea5a238fb41a35106a551e73c8409dfb751ac
for the corrected implementation; no other agent's DS4 tree is accessed.
The 225GiB figure describes hypothetical full FP16 expansion, not DS4 needs.
Older pending entries below are historical.

The owner-requested [routed Q2 expert cache](docs/Q2-EXPERT-CACHE.md) is now
prepared from retained1585: IQ2 gate/up and Q2_K down, six layers within32GiB,
expected28.125GiB payload. All162 encoded kernels remain exact;12 new kernels
are scratch-free. Host28+28 passes;98 fixtures/nine manifests are frozen.
GPU component and original-model measurements are next. This user-requested
cache experiment takes priority over the unmeasured compact-LDS SSM trial.

The [shared-down BN64 experiment](docs/Q2-SHARED-DOWN-N64.md) completes with
zero spills but no component gain: original Q8 236.051699us, fixed F16
242.688258us (+2.811486% time). All numerical checks pass, nine runtime exits
are zero, and .157 is released. Retain **1585.308983 PP /25.16079073 TG**;
fixed UD still needs 6.337447% additional PP. Compact-LDS SSM is next.

Entries below preserve earlier experiment states; the BN64 completion above
supersedes their pending shared-down timing claims.
The [shared-down four-arm component](docs/Q2-SHARED-DOWN-MIRROR.md) now
completes with126 exact output pairs,168 passing FP64 checks and 42 exact mirror
checks. Original Q8 is 228.576839us; generic F16/fixed Q8/fixed F16 are slower
34.258%/13.453%/11.309%. Keep measured model 1585.308983 PP. All nine runtime
exits0/11 artifacts verify and .157 is released. A separate64-token prototype
eliminates compiler spills while preserving 164 other kernels; it remains
unmeasured and outside model dispatch. Full timings and graphs are retained.

The [small shared-down component](docs/Q2-SHARED-DOWN-MIRROR.md) is now wired
for a four-arm Q8/F16 and generic/fixed-shape comparison. Six focused launcher
checks, 142 existing checks and three analyzer checks pass. New .157 host gates
pass 27 Debug and 27 ASan/UBSan tests; 92 fixtures/eight manifests are frozen.
GPU timing remains pending and measured Q2 stays at 1585.308983 PP.

The [fixed-bounds SSM campaign](docs/Q2-SSM-FIXED-BOUNDS.md) now measures
**1585.308983 PP /25.16079073 TG** on the unchanged original2048/tg128 model,
nominal +0.155659% PP versus saved1582.845143. All30 component pairs/60 FP64
checks and21 files against each saved1580/1582 parent pass; component time is
3.167652% lower. Retain the marginal gain and both saved sources. Seven new
commands exit0/30 new artifacts verify; host27+27 is explicitly reused.
All samples and plots are retained and .157 is released. Fixed UD still needs
6.337447% more PP. Compact LDS and small shared-down remain unmeasured.

The following entries preserve the earlier experimental progression; their
then-pending SSM states are superseded by the completed result above.

The [fixed-M/K SSM candidate](docs/Q2-SSM-FIXED-SHAPE.md) measures
**1582.845143 PP / 25.11696030 TG** on the original exact2048/tg128 benchmark,
nominally +0.165699% PP versus saved1580.226725. Retain this marginal gain and
the previous source. All 30 component pairs/60 FP64 checks and 21 parent model
files pass; component time decreases 1.057647%. Seven new command exits and
30 new artifacts verify, with byte-identical host27+27 evidence reused.
Full samples/charts are available and .157 is released. Fixed UD still needs
6.502970% additional PP; fixed bounds is next and remains unmeasured.

The [alternating-buffer SSM campaign](docs/Q2-SSM-PINGPONG.md) completes:
model prefill1554.624652 is1.620152% below saved1580.226725. All30 component
pairs,60 FP64 checks and21 parent model files pass, but component cycle time
increases12.434211% despite a theoretical block limit1→2. Keep1580 as the base
and retain this experiment. Full PP/TG samples and charts are available; .157
is released. Next is the prepared fixed-M/K specialization, still unmeasured.

The [SSM row-group trial](docs/Q2-SSM-ROW-GROUP.md) is complete: component
cycle time improves1.321%, but original-model PP1576.943074 is0.207796% below
saved1580.226725. All30 component pairs/60 FP64 checks and21 parent model files
pass; retain the experiment and keep1580 as the base. Full samples and PP/TG
charts are available. The .157 window is verified released; the other SSM
variants remain unmeasured, with alternating buffers next.

The [SSM follow-up analyzer](docs/Q2-SSM-FOLLOWUP-ANALYSIS.md) now preserves
complete component timings through safe numeric rejection and prints original
model comparisons against saved Q2/UD/1580 references. Eleven local parser and
saved-evidence checks pass; no new GPU result or throughput gain is claimed.

The [SSM follow-up launcher patch](docs/Q2-SSM-FOLLOWUP-RUNTIME.md) supports
fixed-shape, fixed-bounds, compact-LDS and alternating activation slots. The
original preparation passed seven focused and142 existing tests with eight
local capsules. The patch is now applied after row-group completion; pingpong
is measured separately above, while the other three variants remain unmeasured.

The [alternating-buffer SSM follow-up](docs/Q2-SSM-PINGPONG.md) keeps32768 LDS
bytes and zero scratch while reducing source block barriers160→81 versus the
compact-LDS candidate. Local ownership checks and compilation pass;161 other
kernels remain exact. GPU timing/numerical qualification is pending, with
retained Q2 throughput unchanged at1580.226725 PP.

The new [compact-LDS SSM candidate](docs/Q2-SSM-COMPACT-LDS.md) compiles with
49152→32768 shared bytes and222→207 actual VGPRs, zero scratch, and161 other
kernels unchanged. It also doubles K-stage barriers; GPU timing is pending.
The frozen row-group campaign remains first, with measured Q2 still1580.226725 PP.

The [small shared-down experiment](docs/Q2-SHARED-DOWN-MIRROR.md) now has a
four-arm component fixture separating F16 weight caching from fixed-shape
indexing. Local compilation preserves162 production kernels; new arms spill
64/68 bytes per thread, so no gain is inferred from shorter assembly. GPU
execution and model integration remain pending; retained speed stays1580.226725 PP.

Two additional [SSM specializations](docs/Q2-SSM-FIXED-SHAPE.md) reduce static
instruction counts4027→3882/3864 while preserving161 other kernel bodies.
The second adds24 LDS loads; neither has GPU timing or numerical acceptance.
The existing row-group campaign remains frozen and first in the runtime queue.
Retained measured throughput remains1580.226725 PP /25.10411864 TG.

The [SSM row-group experiment](docs/Q2-SSM-ROW-GROUP.md) is now composed locally
with retained1580.226725 PP, preserving its register-scatter kernels and161
other kernel bodies/resources. Launcher and analysis checks pass142+8; both
locally staged capsules verify1027 provider files,88 fixtures and five manifests.
One new component and the original2048/tg128 model await .157 host checks and
fresh coordinated ownership after core's CPU window. No SSM GPU/model result
exists; fixed Q2/UD and saved parent results are reused without rerunning them.

The [Q2 half-output register transpose](docs/Q2-DOWN-REGISTER-SCATTER.md) now
measures1580.226725 PP /25.10411864 TG on the unchanged exact2048/tg128 model,
nominal+0.363371% PP versus saved1574. All705 down/93 consumer comparisons and
21 parent files are exact. The isolated component is slower1.842% down/0.884%
with combine; both results remain visible. Keep both sources. Host27+27 and
13 runtime commands pass;37 artifacts collected and .157 released. Fixed UD
still requires6.679444% more PP; inherited quality/full-curve parity stay open.

The [producer-Q8/integer-down experiment](docs/Q2-PRODUCER-Q8.md) completes at1090.135499 PP /
25.17363991 TG, losing30.763307% PP against saved1574.505432. All64 Q8 format
comparisons and sampled FP64 checks pass; strict MMQ replay retains exit1
for rounding differences. Full-chain component time increases104.0% balanced
and130.8% skew. Preserve the candidate and keep saved1574 as the base. All
1125 artifacts are collected; .157 is released. Independent task quality and
full-curve parity remain open.

The [compact expert chain](docs/Q2-COMPACT-EXPERT-CHAIN.md) completes at 1572.956730 PP /
25.17514880 TG, nominal -0.098361% PP versus saved 1574.505432. All 96
component pairs and 21 parent model files match; independent routing and
packing checks pass. Complete component time increases 0.287% balanced and
0.413% skew. Preserve the experiment and keep scaled-wave-pack as the base.
All 13 runtime commands exit zero; 469 artifacts verify and the GPU is released.
Full parity and inherited task quality remain open.

Expert-ordered scaled-Q2 activation trial completes at1571.009498 PP, nominal
-0.222034% versus saved1574.505432. Its packing/down component saves4.745116%,
but all21 exact parent model files accompany no whole-model speed gain. Keep
saved1574; see [results and graphs](docs/Q2-SCALED-EXPERT-ORDER.md). Full parity and inherited quality remain open.

The [wave-owned Q2 activation pack](docs/Q2-SCALED-WAVE-PACK.md) completes at
1574.505432 PP /25.17589001 TG, nominal+0.056191% PP against saved1573.621201
with overlapping ranges. Retain both sources.52 component pairs and21 parent
model files are exact; the independent fixture's preserved numeric exit1 is
fully attributed to signed zero in both arms. Packing/down time falls0.632%.
Fixed UD1685.777092 still needs+7.067086% PP; GPU released. Independent inherited
quality and full-curve parity remain open.

The preceding shared-Q8 gate/up fusion completes at1573.621201 PP /25.11363913 TG,
nominal+0.121187% /-0.371646% against saved1571.716479 /25.20732109. Preserve
both sources: PP ranges overlap. All43 component pairs,24 sampled FP64 checks
and21 parent model files pass; the complete shared-expert component saves3.309%
time. The new kernel removes two F32 intermediates without new allocations or
spills. Fixed UD1685.777092 still requires7.127248% more PP. GPU released;
inherited task quality and full-curve parity remain open.
[Disposition](config/q2-shared-q8-pair-disposition.json),
[all model samples](docs/figures/q2-shared-q8-pair-model-wrapped.csv),
[remaining work](docs/Q2-OPTIMIZATION-FOLLOWUP.md).

The [cooperative aligned Q8 fetch](docs/Q2-Q8-ALIGNED-PAIR.md) completes at1496.176691 PP /25.17052112 TG, a4.806197% PP regression against saved1571.716479. All102 component pairs and21 parent model files are exact. Preserve the negative candidate and keep1571 as the base. GPU released; [remaining-work inventory](docs/Q2-OPTIMIZATION-FOLLOWUP.md) distinguishes new mechanisms, pending integration and qualification.

The [saved1571 diagnostic](docs/Q2-CURRENT-BEST-PROFILE.md) completes without GPU rebuild or Q2/UD reruns. Current PP kernel costs are293.227ms Q8/F16 dense,239.500ms IQ2 gate/up,186.168ms HC combine/norm and161.558ms Q2 down. The unprofiled1571.716479 PP result remains unchanged; a distinct aligned-pair Q8 fetch hypothesis follows. GPU released; quality/curve parity remain open.

The [fixed-width half consumer](docs/Q2-HALF-FIXED-WIDTH.md) completes at1569.533792 PP /25.16043516 TG, nominal-0.138873% PP against saved1571.716479. Keep the1571 parent. The38% instruction reduction yields only a small component change; normalization and eight model logit files differ. Tokens match; independent quality remains open.

The [eight-value half consumer](docs/Q2-HALF-CONSUMER-EIGHT.md) measures1571.716479 PP /25.20732109 TG: nominal+0.102547% PP against saved1570.106384, with overlapping ranges.105 component comparisons and21 parent model files are exact. Both sources are retained; inherited quality/full curves remain open. Fixed UD1685.777092 still requires7.257073% more PP.
# Synapse LIE — original Q2 support for official Gufo

A new exact partition selector reduces isolated128K C1 selection latency by
22.43% on .157;32K/64K regress, so deep-context integration remains pending.
All56 complete masks match the retained kernel and an independent sort. This
is component evidence, not a model throughput result. [Progress](docs/PROGRESS.md),
[all samples](config/q2-select-partition-results.json).

The [eight-half output-store candidate](docs/Q2-DOWN-HALF-VECTOR.md) completes
at1570.106384 PP /25.18915597 TG: a small nominal+0.201424% PP versus saved
1566.950178, with all21 parent model files exact. All720 down and108 consumer
pairs pass. Retain both sources and the small gain; UD still needs+7.367062%.
GPU ownership is released; inherited quality and full-curve parity remain open.

The [paired-half epilogue experiment](docs/Q2-DOWN-HALF-PAIR.md) completes at
1566.950178 PP /25.19259094 TG, nominally+1.271715% PP versus saved1547.273268
and+8.539144% versus fixed Q2. All513 down-output/99 consumer pairs and21
saved parent model files are exact. UD1685.777092 still needs+7.583324%.
The GPU window is released; independent inherited F16 quality and full-curve
parity remain open. Preserve both sources without promoting a runtime default.

The [Q2 half-output storage experiment](docs/Q2-DOWN-HALF-STORAGE.md)
completes at1547.273268 PP /25.17198641 TG, nominally+2.394022% PP versus
saved1511.097261 and+7.176169% versus fixed Q2 1443.672867. The original
exact2048/tg128 comparator is unchanged; UD1685.777092 needs another8.951478%.
The F16 output payload halves200→100MiB while allocation capacity stays fixed.
All315 rounding/99 consumer checks pass; model tokens match but eight logit
files differ (max parent KL0.00269324). Retain both sources; independent quality
and full-curve parity remain open. All13 commands exit0/37 artifacts verify,
the GPU window is released, and no runtime default is promoted.

The earlier scaled-down live-store result is retained at1506.753016 PP and
does not replace the1511 parent. Historical entries below retain their dates
and comparator scope.

The [scaled Q2 down output-reuse candidate](docs/Q2-DOWN-OUTPUT-REUSE.md)
completes at1501.068984 PP /25.11985944 TG, a0.581733% PP regression against
the saved1509.852296 parent. All135 component pairs and21 parent model files
are exact. Retain the measured negative and keep the1509 base; all13 commands
exit zero/37 artifacts verify and the GPU window is released. A source-only
audit confirms the old IQ2 unread-store predicate can be composed with that
base; this next composition has no new runtime result.

The [IQ2 paired-row candidate](docs/Q2-IQ2-WIDE-PAIR.md) completes at
1494.649738 PP / 25.19840692 TG, a 1.006890% PP regression against the saved
1509.852296 parent. All 84 component pairs and 21 parent model files are exact.
The wider tile remains a measured negative; the 1509 parent stays the next
composition source. All 13 commands exit zero and 37 artifacts verify; the
GPU window is released. The [remaining-work inventory](docs/Q2-OPTIMIZATION-FOLLOWUP.md)
separates unimplemented ideas, measured components awaiting composition and
completed negative experiments. No new GPU test is scheduled by that recap.

The [four-lane IQ2 producer](docs/Q2-IQ2-LANE-COMMIT.md) completes on .157:
PP1509.852296/TG25.20625148, nominally+0.312263% PP versus saved1505.152258.
All81 component pairs and21 parent model files are exact, while component time
increases0.606644–2.408259%. Retain this small positive model result as the next
composition source, without claiming a stable causal gain or runtime promotion.
Host27+27 and all13 commands/37 artifacts pass; the GPU window is released.
Original Q2/UD controls remain unchanged; fixed UD1685.777092 still requires
11.651788% more prefill throughput. Q4 and the full curve remain deferred.

The [1KiB IQ2 sign-mask candidate](docs/Q2-IQ2-SIGN-MASK.md) completes on .157
at PP1504.885103/TG25.17103717. Prefill differs-0.017749% from saved best
1505.152258 with overlapping ranges; retain the marginal candidate while
keeping that parent as the base. All81 component outputs and21 parent model
files are exact; the small component gain adds no established model speedup.
All13 commands/39 artifacts verify,97 guards and25 Debug/25 ASan pass.
The window is released; Q4 stays deferred and the fixed comparison stays unchanged.

The [new fused IQ2 table](docs/Q2-IQ2-FUSED-GRID.md) completes on .157 at
PP1331.128807/TG25.11415619, an11.561850% prefill regression against saved
best1505.152258. All81 component output pairs and21 parent model files are
exact despite fewer static instructions. The full candidate, samples and
graphs remain preserved; the1505.152258 provider stays the base. All13
commands/39 artifacts verify and the GPU window is released. Q4 stays deferred.

The [Q4 one-shot](docs/Q4-ONESHOT.md) stops before inference because the plain Antirez Q4 GGUF lacks required rope.dimension_sections metadata. Exit1 and original evidence are retained, the window is released, and the owner defers Q4 and resumes Q2 from the saved1505.152258 prefill parent. No followup Q4/UD test is started.

An owner-requested [one-shot original Q4 comparison](docs/Q4-ONESHOT.md)
is prepared using the two retained reference/candidate binaries, unchanged
exact2048/tg128 timing and no compilation. This is a single separate campaign,
not a new recurring Q2 check. Engine sources and the Q2/UD target are unchanged.

The [new IQ2 raw/selective-Q2 composition](docs/Q2-IQ2-RAW-SELECTIVE.md)
completes on .157 at PP1503.961988/TG25.19241290. Its nominal prefill change
is-0.079080% versus the saved IQ2 raw parent1505.152258, with overlapping
samples; that parent remains the base. All21 parent model files and nine
replays are exact. The marginal selector and full composition stay preserved;
10 commands/33 artifacts verify, host Debug/ASan25/25 each pass and the GPU
window is released. No old component or qualified control is rerun.

The [ordered Q8 K16-phase candidate](docs/Q2-Q8-K16-PHASES.md) now completes66 exact
component output pairs and its original fixed model on .157.
PP1501.482502/TG25.17806319 changes prefill
-0.243813% versus saved IQ2 parent1505.152258. The retained
base is PP1505.152258; fixed UD1685.777092 remains unmet. All21
parent model files are exact, host Debug/ASan25/25 each pass and the GPU window
is released. No qualified controls/cohorts or curve are rerun; full values and
graphs are retained.


The [new scaled-Q2 down extraction candidate](docs/Q2-DOWN-RAW-PREFETCH.md)
now completes117 exact component output pairs and its original fixed model on
.157. PP1503.711045/TG25.16358276 changes PP
-0.095752% versus saved IQ2 parent1505.152258. The retained
base is PP1505.152258; fixed UD1685.777092 remains unmet. All21
parent model files are exact, host Debug/ASan25/25 each pass and the GPU window
is released. No qualified controls/cohorts or curve are rerun; full values and
graphs are retained.


This isolated workstream adds the original antirez Q2 GGUF to official Gufo
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`, without the antirez Qwen engine.
The acceptance target is **Q2 at least as fast as UD in both prefill and decode
at every point of the requested context curve**. The
[canonical comparison contract](docs/Q2-CURVE-PARITY.md) restores Gufo's HTTP
pp2048/tg128 prose workload and ordered cached-prefix depths from 0 to 128K.
The [ordered-IQ2 four-arm comparison](docs/Q2-IQ2-CANONICAL.md) measures
ordered IQ2 decode **4.055–5.526% above UD at all eight depths**, preserving all
20 Q2 request/output histories. Prefill remains **7.348–9.299% below UD at0–16K**;
long-context crossings remain sensitive to UD variability. Whole-curve parity
and independent model numerical qualification remain open. The complete graph
and CSV retain the candidate, UD and both unchanged Q2 controls.

The [DeepSeek-inspired mixed 128/64 tile comparison](docs/Q2-IQ2-MIXED.md)
uses unchanged numerical kernels with a new C17 descriptor map. Its host
qualification passes 22/22 Debug and 22/22 ASan/UBSan on .157. The GPU comparison
now saves1.487–4.148% of complete component time across four measured-routing
cases, or1.723–3.765% including map construction/upload. All ten output pairs
are exact and independent FP64 checks pass. The full-tile control costs0.3%
more; no model prefill gain is claimed. Full results, graph and140-sample CSV
are retained, and the GPU window is released.

Its [complete four-arm model comparison](docs/Q2-IQ2-MIXED-CANONICAL.md) now
finishes all eight depths. All 20 Q2 histories replay exactly, but mixed-map
prefill is 4.331% lower at depth 0 and 0.750% higher at 128K than the repeated
unchanged control; no uniform model gain is established. Q2 PP remains below
UD at every point. The graph retains both controls, the candidate and UD,
with all 32 observations and complete request durations in the CSV. The broader
latency, concurrency, resource and quality acceptance gates remain open.

The [exact historical counting replay](docs/Q2-COUNTING-REGRESSION.md) confirms
1435.999/1440.579/1443.673 PP for old/ordered/mixed Q2, against 1685.777 for fresh
UD. Every saved Q2 output and logit file remains exact. The old 1439 result is
reproduced on its original repetitive input; it is not a canonical prose rate.
The complete four-arm graph includes all measured sessions and warmups.

The [fixed-shape norm full-model comparison](docs/Q2-NORM-FIXED-MODEL.md)
now completes on that exact2048 reference: candidate1444.467 PP versus
1444.863/1443.057 for unchanged Q2 controls and1688.699 for fresh pristine UD.
The PP differences remain inside observed control variation. All tokens match,
but logits change; component rejection and numerical gates remain. The owner
requests retaining the marginal candidate for targeted composition. All111
host/model artifacts verify; the GPU window is released and no curve is admitted.
The [renewed DeepSeek/shared-Q8 audit](docs/Q2-DEEPSEEK-SHARED-PREFILL.md)
identifies two remaining producer/fusion hypotheses without a new GPU run.
The [raw-HC shared-Q8 producer](docs/Q2-SHARED-Q8-PRODUCER.md) now has an
isolated source and complete-cycle fixture. Existing device kernel bodies are
unchanged; FFN cache publication enables their existing Q8 output. Host Debug
and ASan/UBSan each pass22/22 on `.157`. The completed GPU component preserves
all50 reference/candidate output checks and records90 timing samples:
producer time falls4.39%, complete shared-expert time2.01–2.08%, with15/15
paired wins. The original independent GPU format rejection at127/2048 is now
traced to cross-stream fixture initialization: the saved-array replay passes
40/40 same-stream outputs. Its original exit1 and97 artifacts remain.
The candidate is retained, the GPU window released,
and no new model rate or context curve is claimed.

The [latest DeepSeek prefill comparison](docs/Q2-IQ2-PREFILL-REUSE.md) completes
four GPU component arms. Block-scale reuse saves 0.815–3.743% of complete-cycle
time on recorded short/128K routing shapes against the repeated reference;
the full-tile control costs 0.445% more. All 102 output arrays remain exact and
51 independent checks pass per arm. Shared-codebook staging has mixed results
and does not advance. The subsequent native C model comparison establishes
no uniform scale-reuse gain, so the candidate is not promoted.

The [native canonical model comparison](docs/Q2-NATIVE-SCALE-CURVE.md) completes
all four 0–128K curves: 32 accepted points, 32 zero model-command exits and 68
verified artifacts. Both complete Q2 history comparisons are exact. At 128K,
scale Q2 gives 1127.232 PP against 1157.600 for the repeated reference. The
unchanged d0 control itself rises 851.328→1246.179, so the first-to-second
increase cannot be credited to the patch. All values, including the measured
UD dips, remain in the four-arm graph and full CSV. The GPU window is released.

The final wrapper and native client pass 22/22 and 3/3 respectively in Debug
and ASan/UBSan on .157. All twenty real canonical request/reply/count histories
also match the old driver. A separate [scaled-row input reuse probe](docs/Q2-SCALED-ROW-REUSE.md)
removes a second input read. Three GPU component arms now show about 15% less
packing time and 0.4–1.8% less complete pack/down time against the repeated
control, with identical whole-buffer outputs. Every arm preserves the same
fifteen numerical rejections and exit 1. This is no new model PP/TG result;
the candidate remains isolated and the GPU window is released.
Its [native canonical model comparison](docs/Q2-NATIVE-ROW-CURVE.md) completes
all four 0–128K curves, with 32 zero model-command exits, 68 verified artifacts
and exact Q2 request histories. Row reuse is below the repeated control in
four of eight PP points and its depth-zero TG is 18.026% lower. It is not
promoted. The unchanged Q2 depth-zero PP itself rises 849.444→1255.841;
all control variation and UD observations remain in the full graph and CSV.
The GPU window is released and the complete parity target remains open.

The separate [live-stage store-mask comparison](docs/Q2-LIVE-STAGE.md) completes
three GPU component arms: all 51 independent checks pass per arm and all 102
output arrays match. Complete cycles save 0.817–2.081% against the final
reference on recorded routing shapes. Two cases fail the frozen advancement
threshold, so no further model curve is launched. All 105 samples and the
graph are retained; the GPU window is released. Existing host qualification
is reused after exact comparison of all sixteen measured files.

The [paired norm at 2040 rows](docs/Q2-NORM-RAGGED.md), the actual canonical
depth-zero size, saves 2.658%/6.772% in complete ordinary/MoE component cycles,
with exact paired output and unchanged independent down failures. This selects
one model point before another full context curve. No model gain or complete
Q2/UD parity is established by the component result.

The completed [focused native model diagnostic](docs/Q2-NORM-POINT.md) retains
all twelve samples and both controls, with exact Q2 histories. Its three
prompts contain 2040/2032/2053 tokens and are not identical-input repetitions.
Observed +1.532%/+1.664% PP differences on the two affected inputs remain
exploratory. They do not update the [fixed 1443.673 Q2 / 1685.777 UD
reference](docs/Q2-VALIDATION.md#comparators-and-preparation); improvement on
that comparison has not been measured. Independent quality and whole-curve
parity remain open; no full sweep follows.
Further context-curve tests wait until Q2 matches UD on the fixed comparison.
Until then, performance work uses relevant component controls and that same
model point; small gains and cumulative checkpoints do not bypass this gate.
The [fixed-shape paired norm probe](docs/Q2-NORM-FIXED-SHAPE.md) is rejected:
despite37% fewer static instructions, its complete2048-row cycles save only
0.648% ordinary /0.125% MoE against the repeated control and introduce output
differences. All60 component samples remain available. The component gate
admits no model test. The later owner-requested exploratory
comparison above preserves this rejection and the fixed1443.673 Q2 /1685.777
UD reference. The candidate remains isolated for targeted composition.

The subsequent [PLE four-arm comparison](docs/Q2-PLE-CANONICAL.md) completes
all eight depths and retains both unchanged ordered-Q2 controls. It establishes
no stable additional PLE gain: at 128K candidate/control PP is 1156.229/1154.364,
versus UD 1275.705 token/s. Candidate prefill remains below UD at every point.
All 20 Q2 request/output histories replay exactly; the full graph and 32-row CSV
preserve short-context variability and UD's low decode observations as measured.

The completed [canonical routing diagnostic](docs/Q2-ROUTE-PROFILE.md) records
7248 layer-count observations, preserving all 20 Q2 histories. On the accepted
large prefill calls, 48.612–50.855% of paired epilogue fragments are empty; the
matrix loop already skips their WMMA work. A separate
[uniform epilogue guard](docs/Q2-IQ2-LIVE-EPILOGUE.md) and its early-exit variant
now complete their GPU comparison on `.157`. All 51 independent numerical
checks pass in each of the three arms, and both candidates preserve all 102
output arrays exactly. Their timing changes are small and mixed: the early exit
saves 0.111–0.818% in the four measured-routing component cases, while the
full-tile control takes 0.647% longer. Neither variant advances to a full model
comparison. These are complete component-cycle times with synthetic operands,
not model prefill rates. The report retains all 105 samples, a graph and the
unchanged host 21/21 Debug and 21/21 ASan/UBSan qualification.

Two earlier [complete paired curves](docs/Q2-CANONICAL-REPEATS.md) measured the
reference provider on
`.157`, with every physical token count, PP/TG duration, graph and CSV.
Reversing model order does not confirm the first pair's near-parity at128K:
Q2 is **10.455% below UD in PP** and **2.263% below in TG** there in the second
pair. At depth0 its PP deficit is49.795%. All40 same-model request histories
and completion hashes replay exactly. Both metrics' means remain below UD at
all eight points; the observed variability needs attribution.
Both models use the same C17 executor-call timer; published Gufo scheduler
timing is not asserted identical. The [first pair](docs/Q2-CANONICAL-HTTP.md)
remains retained separately.
Historical counting-prompt tests, including the 1411→1439 prefill result,
remain separate diagnostics. Existing numerical rejection remains; the
attribution retains the full canonical workload.

The [canonical PLE attribution](docs/Q2-CURVE-PROFILE.md) is complete on `.157`:
at depth zero Q2 host PLE waiting is 1180.492 ms versus UD 113.939 ms, falling
to 138.881/112.701 ms at 128K. Process reads are 2046.773/98.359 MiB at depth
zero. Host waiting can overlap GPU work; it is not guaranteed recoverable time.
Both profiles preserve all 40 request/output histories and remain separate
from throughput results. Host checks pass 19/19 Debug and ASan/UBSan.
The verified window is released to core; no Q2 remote job or retry remains.

The [official DeepSeek source audit](docs/Q2-DEEPSEEK-AUDIT.md) identifies
mixed expert full/tail tiles and packed integer IQ2 sign expansion as distinct
opportunities. The [packed-sign decode experiment](docs/Q2-IQ2-SIGNS.md)
reduces the complete 512-expert rotating component cycle from 85.352 to
50.047 µs (41.364% less time), with 110 byte-exact output comparisons after
constraining scale rounding. This is component evidence, not a model speedup.
The canonical whole-model path, complete-history comparison and three-series
plot export pass 19/19 Debug and ASan/UBSan host checks on `.157`. Core released
its window, and fresh Q2 admission at 00:51:48 UTC on 2026-10-04 starts the
full-MMQ baseline/ordered-candidate/UD campaign.
The [completed Q2 order control](docs/Q2-IQ2-CANONICAL.md) measures
**4.446–5.188% higher full-model decode** at every depth with the ordered
candidate. All 20 request/output histories replay exactly. An unchanged Q2
repeat reproduces the apparent PP increase, so it is not credited to this
kernel patch. The final UD comparison is complete, and the verified window
is released at 01:33:37 UTC. Full Q2/UD parity and model quality remain open.
Histogram tile selection is already present, while D2R and producer-Q8 reuse
are inactive stubs in the pinned DeepSeek HIP port.

The [active WMMA prefill follow-up](docs/Q2-DEEPSEEK-AUDIT.md#follow-up-in-the-active-prefill-wmma-loader--2026-10-04)
now removes the dedicated gate/up loader's sign-table lookup in an isolated
source, retaining the measured decode improvement. Device assembly trades eight
loads for extra integer instructions with unchanged register allocation. Two
full-size component cycles now complete on `.157`: all 20 independent checks per
arm pass and 22 full output pairs are exact, but the candidate takes 2.49–2.58%
more time. It is not advanced to a canonical model arm.
Numerical failures retain their output arrays and performance samples with exit1;
they cannot become a successful qualification through partial reporting.

A separate [PLE cache-first candidate](docs/Q2-PLE-CACHE-FIRST.md) consumes
resident rows before colliding misses can replace them. Capacity and all row
values are unchanged. The paired control/candidate host path is now wired,
with distinct colliding row contents and retained actual read counters.
The paired suite passes 21/21 Debug and 21/21 ASan/UBSan on `.157`: the original
reader rereads 120–128 initially resident rows in each collision fixture, while
the candidate rereads none and preserves every value. The completed canonical
campaign composes only this reader
with measured ordered IQ2 decode, retaining an unchanged control before and after
the candidate plus pristine UD. It does not establish a stable model gain;
the PLE candidate is not promoted. The earlier IQ2 comparison remains unchanged.

The [ragged HC library experiment](docs/Q2-HC-LIBRARY-RAGGED.md) is complete.
Its 41–48% component time saving at 2042/2047 rows translates to only
**1.975% full-model prefill gain at 2042 tokens**, with no measured decode gain.
The [three-point diagnostic comparison](docs/Q2-HC-LIBRARY-RAGGED-MODEL.md)
still misses UD parity. Library FP64 and row-position checks fail at unchanged
limits; the candidate is not promoted. The `.157` window has been released.

A [decode sequence audit](docs/Q2-HC-DECODE-ATTRIBUTION.md) now separates HC up
from generic kernel groups in the retained traces. Q2 HC up plus preparation
costs 1.003 ms/token more than UD, alongside 1.296 ms/token extra HC down.
Routed experts are already faster there. These are diagnostic stage costs,
not a new throughput result or guaranteed recoverable savings.

The [exact historical C17 benchmark comparison](docs/Q2-DECODE-BASELINE.md)
now confirms UD's original **26.049 token/s** reference: fresh UD measures
**26.061**, versus **25.514 for Q2** at 2042 physical prompt tokens and 128
completed decode steps. Q2 remains **2.099% slower** in decode and **18.079%
slower** in prefill (1362.819 versus 1663.579 token/s). The original benchmark,
ABI and adapter are frozen unchanged; both providers were fully rebuilt on
`.157`. All 36 historical UD output/frontier witnesses replay exactly.

At 502/8191 prompt tokens, Q2 decode is 26.184/25.483 versus UD 26.865/25.970.
The report includes every sample, PP/TG duration, CSV and standalone graphs.
The previous strict diagnostic's 25.080 Q2 / 25.463 UD comparison has different
sampling cost. Restoring the original benchmark does not establish a GPU
speedup; Q2's twelve checked 2042-token witnesses match that diagnostic.

The [scalar HC reduction candidate](docs/Q2-HC-DECODE-REDUCTION.md) passes
11 independent FP64 cases and 27 complete byte-exact output pairs. Reducing
123 to 91 static instructions saves only **0.3345% component time**
(30.272 to 30.171 microseconds). It remains component-only, without promotion
or a full-model speedup claim. The same multiply/load loop and traffic remain.

Existing operator failures and qualified-reference KL **0.002996 > 0.002**
remain rejected. Both host configurations pass **17/17** tests; the completed
campaign verifies **90 artifacts** and **4079 source-file instances**, with
19 command exits zero. The GPU window is released; parity is not met.
The preceding [paired norm/library addition](docs/Q2-LIBRARY-NORM.md)
retains its separate **+1.953% prefill** evidence.

The preceding [composed Q2/UD profile](docs/Q2-SCALED-LIBRARY-PROFILE.md)
locates 70.29% of the then-remaining extra prefill kernel time in activation
preparation and HC down. The new paired producer now saves time with the
actual library consumer; its standalone cycle reductions are 2.53% ordinary
and 6.12% MoE, with 80/80 complete hash pairs exact. These component percentages
are not added to the measured model gain above.

The preceding [scaled + HC-library comparison](docs/Q2-SCALED-LIBRARY.md) combines
two separate arithmetic improvements and measures another **1.86% prefill gain**:
1386.762 to 1412.563 token/s, with prefill falling 1.476821 to 1.449847 seconds.
Fresh UD reaches 1660.059 token/s: Q2 remains **14.909% below UD** in prefill
and 0.642% below its 24.273 decode calls/s. All nine token files match the
scaled base, but eight logit files change and the qualified-reference KL maximum
is 0.002996, above the unchanged 0.002 limit. The source remains experimental.
Every sample, duration and numerical failure is preserved with graphs and CSV;
181 artifacts verify and the GPU window is released. Q2/UD parity is not met.

The preceding [cumulative comparison](docs/Q2-COMBINED.md) tests the compatible
retained optimizations together with exact vector conversion and prepared PLE.
Fresh same-fan 2K controls show no additional gain: retained PP changes
1344.795 to 1341.148 (-0.271%), scaled PP 1388.492 to 1383.503 (-0.359%).
All 21 files match each addition's own base. Fresh UD reaches 1659.557 PP;
combined scaled remains 16.634% below it, with its existing numerical rejection.
Complete rates, prefill/decode durations and every sample have graphs and CSV.
At 8K, C17 lookahead overlaps preparation but improves only 0.122%
over native, with overlapping samples; all 432 frontiers and cancellation pass.
Nine runners and 176 artifacts verify, and the GPU window is released.

The earlier [scaled-input experiment](docs/Q2-SCALED-INPUT.md) improved C1 prefill
1336.121 to 1378.319 token/s (+3.16%), but fails targeted numerical checks and
trailed its contemporary UD reference by 18.10%. It is not promoted. The owner-requested
[Terminal-Bench comparison](docs/Q2-TERMINAL-BENCH.md) now passes its original
smoke task on all three variants (5/5 verifier checks each); the full Core-19
baseline stopped at the 98 C thermal guard after two completed tasks (one pass,
one verifier failure). The other full arms have not started. The candidate uses one extra agent step on
that task, so this is no general quality or efficiency equivalence claim.
The protocol documents all observed serving ceilings and bounded, streaming
evidence collection for long runs; its host guards pass 15/15 on `.157`.
The earlier [HC160 algorithmic reduction](docs/Q2-HC-ROW160-INSTRUCTIONS.md)
keeps160 rows and removes14.7% of emitted main-loop instructions. Two `.157`
comparisons show no useful speed gain, with all22 outputs exact and inherited
numerical failures retained. No model change is selected from that screen.
Scaled-input previously gained +3.16% in its first cohort and +3.25% in a fresh
control; the later library composition above gains another measured +1.86%,
still outside the numerical gate.
The [measured tile experiment](docs/Q2-SCALED-TILES.md) rejects global 64/128-row
selection: tile128 adds 18.09–22.18% component time; tile64 only saves 4.49%
in the 64-active-expert routing. All tile outputs agree exactly, while 48
inherited original-input numerical failures remain (actual exit 1).
The [conversion experiment](docs/Q2-NARROW-VECTOR.md) passes all 192 GPU cases
and both complete consumer outputs. Conversion alone saves 3.6–3.9% time;
complete cycles overlap at only 0.8–1.4% median reductions. No model change
is selected. Both reports include every sample and standalone graphs.
At the owner's request, `.157` now uses [fans reaching 100% at 82 C](docs/Q2-FAN-CURVE.md),
persisted through the AXB35 configuration and fan-only startup loader.
The 98 C software limit is corrected to CPU only. New Q2/UD performance arms
must share this cooling policy; no gain is yet attributed to it.
Those component runs are collected/hash verified and their window was released.
The later cumulative campaign has its own coordination record. Full Core-19
and Q2/UD parity remain open.
The [C17-controlled GPU overlap trial](docs/Q2-SHARED-OVERLAP.md) now runs shared
and routed experts on separate streams with bounded buffer ownership. CPU
Debug/ASan each pass 13/13, 32 GPU lifecycle cases pass, and all 21 complete-model
files are exact. Prefill falls 1336.260 to 1322.514 token/s (-1.03%); decode is
unchanged. The variant is retained as evidence and is not selected.
The [GPU dataflow/code-organization audit](docs/Q2-GPU-DATAFLOW.md) maps existing
overlap, scratch lifetimes and the limits of internal reactive scheduling.
A 741-line routed-module extraction preserves all 146 compiled kernel bodies.
The resulting [F32 scatter experiment](docs/Q2-DOWN-SCATTER.md) preserves every
checked output but adds 2.376% component time; it is rejected without model runs.
The earlier [80-row HC down experiment](docs/Q2-HC-ROW80.md) lowers isolated
projection time 5.71%, but complete-model prefill changes only +0.104% with
overlapping ranges. All 21 model files remain exact; the candidate is not
selected. Full rates, durations, samples and graphs are retained.
The earlier [deferred HC normalization screen](docs/Q2-HC-DEFERRED-NORM.md) avoids
the large F32 norm buffer but adds 10.29% ordinary cycle time and introduces
new complete-output differences. A 1.89% MoE median decrease is unqualified;
all timings and failures are retained, with no model run or promotion.
The earlier [complete HC sequence experiment](docs/Q2-HC-SEQUENCE.md) measures
the norm producer and its down consumer together. Paired F32/F16 output adds
26.69% ordinary / 9.31% MoE time; the half-row geometry does not recover the
regression. All complete outputs remain exact, with one common independent
tiny-input failure retained. Neither variant is selected. Full samples,
graphs and the buffer-lifetime analysis are recorded; no reactive or model
speedup is inferred from these synthetic tests.
The [reassessment](docs/Q2-REASSESSMENT.md) reconciles the warm GPU
gap, measured reactive PLE benefit and read-only historical DS4 results.
Fused WMMA attention is already active in both Q2 and UD. New exact tile48/64
component comparisons regress by 4.40–7.51%; the next investigation concerns
documented activation and accumulation boundaries, with numerical acceptance
still open. No new model speedup or engine promotion is claimed by that recap.
The subsequent [single-chain HC screen](docs/Q2-HC-SINGLE-CHAIN.md) regresses
down component time by **14.14%** and adds eight independent numerical failures;
it is rejected without a complete-model benchmark. Fresh retained Q2/UD traces
pass all 28 replay checks and locate 319.49 ms of additional prefill kernel time.
The separate [bitfield/conversion probe](docs/Q2-BIT-CONVERSION.md) finds identical
extraction assembly for bitfields and shifts, but fewer instructions for a
bounded packed-FP16 construction. That is static evidence, with no new runtime
speed claim; direct bit construction remains an applicable optimization technique.
The [shared-palette follow-up](docs/Q2-STAGED-PALETTE.md) halves those duplicated
mixed-half FMA instructions at equal tile48 register/LDS counts and preserves
all checked outputs, but component time rises **0.98%**. It is not selected;
full samples, numerical evidence and closure are retained.
The [HC row-reuse comparison](docs/Q2-HC-ROW-REUSE.md) also preserves outputs:
320-row tiles add 3.18% component time, while a 160-row tile's initial -1.33%
changes to +0.44% in reverse-order confirmation. Neither variant is selected.
The runtime patch is implemented. Parser/sanitizer, independent synthetic HIP
operators and original-model C1 screens run on `.157`. The latest retained
development candidate, [paired HC up](docs/Q2-HC-UP-CHAINS.md), builds on the
[Q2 affine palette](docs/Q2-AFFINE-PALETTE.md) and preserves the
[HC16 decode gain](docs/Q2-HC-DECODE-WAVES.md). Fresh 2K prefill rises
**1312.92 -> 1335.84 tokens/s (+1.75%)**, with all 21 saved model files
byte-exact. Decode measures **24.092 calls/s**, 0.0813% below the reference
with overlapping sample ranges and unchanged scalar source.
**The performance requirement is not met:** fresh UD reaches 1671.71 PP/24.333
TG; selected Q2 trails by 20.09% and 0.99%. These short sequential screens
do not establish zero-margin parity. Earlier checkpoint drift and independent
model qualification remain unresolved; the qualified runtime patch is unchanged.
The subsequent [wider HC down screen](docs/Q2-HC-DOWN-WIDE.md) preserves all
22 operator outputs but selects none of its three variants. Component time
changes -0.80% with overlapping samples, +194.17% with one-block staging,
and +9.74% with contiguous stage reads. All four arms retain the same four
numerical-control failures. No original-model run was justified by these
results; paired HC up remains selected. Complete samples, graphs and CSVs
are retained, and the GPU window is released.
The [fresh GPU profile and HC follow-up](docs/Q2-PREFILL-GAP.md) localize
321.10 ms of additional Q2 prefill kernel time. Two compiler-boundary probes
preserve all component outputs but regress time by 7.93% and 6.12%; both are
rejected. The subsequent [HC data-reuse comparison](docs/Q2-HC-DATA-REUSE.md)
rejects direct fragments and paired accumulation waves. Combining paired waves
with coalesced reads saves 5.04% component time, but complete-model prefill
changes -0.30%, with all 21 reference/candidate output files exact. The palette
source remained selected at that checkpoint. The subsequent
[bounded HC library comparison](docs/Q2-HC-LIBRARY.md) finds seven
zero-workspace algorithms at both tested workspace caps. The best
down candidate saves 16.97% component time and raises complete-model prefill
to **1341.37 tokens/s (+2.06%)**, still 19.47% below fresh UD. Greedy tokens
match, but logits change and independent operator limits fail; it remains an
isolated performance lead. Complete rates, durations, samples and graphs are
retained. No numerical limit is relaxed or runtime promotion made.
The subsequent [HC consumer-narrowing comparison](docs/Q2-HC-INPUT.md) preserves
all 21 saved model outputs but lowers prefill to **1289.12 tokens/s (-2.05%)**,
despite a 6.34% component time saving. It is rejected; complete rates, durations
and every measured sample are retained with a graph. One additional synthetic
FP64 case fails on both identical paths at the unchanged threshold. Fresh
profiles locate the loss: removing 96 narrowing calls saves 60.19 ms, but the
consuming HC down projection adds 90.67 ms. All 28 profile replay checks pass;
the experiment does not establish a hardware cache cause.
The prior [expert-kernel experiment](docs/Q2-EXPERT-STACK.md) produced the main
prefill gain: 1240.52 tok/s, up 88.29% over the previous HC checkpoint.
The initial unoptimized screen was 48–66% slower in prefill and 16–17% in decode.
See the [complete results and plots](docs/Q2-RESULTS.md) and the now-qualified
[Q2/UD phase profiles](docs/Q2-PROFILING.md). The first WMMA down
[experiment](docs/Q2-DOWN-EXPERIMENT.md) improved PP by 34–64% but exceeded the
saved-logit limit and was rejected. The subsequent
[integer scheduling experiments](docs/Q2-REGISTER-EXPERIMENT.md) reduce static
register spills but fail exact operator replay. The original runtime is restored;
the subsequent owner-authorized [performance exploration](docs/Q2-PERFORMANCE-EXPLORATION.md)
measures +13–42% PP for bounded K and +1–28% for the barrier. Numerical work
and the overall no-regression target remain open.
The separate [F16 HC down experiment](docs/Q2-HC-EXPERIMENT.md) measures a
2.86x component speedup and about 12% higher model decode, with original weight
bytes. The fresh reference is thermally interrupted; the comparison is
incomplete and the candidate remains 5.7% below UD decode at 2K.
The subsequent [HC prefill WMMA experiment](docs/Q2-HC-PREFILL.md) completes both
matched model arms: PP rises from 608.8 to 658.8 tok/s (+8.22%), TG stays near 23.
All changed synthetic operator cases pass; greedy tokens match, but model logits
differ. The candidate still trails UD and remains isolated. The owner-approved
test ceiling is now 98 C inclusive, with lower exposed hardware limits retained.

The packed activation move passes 30 independent GPU operator cases, 32 exact
packing/down/chain checks and 42 saved-model comparisons against fresh/retained
Q2 references. Fresh UD also replays all 21 retained model buffers exactly.
[Complete samples and graph](docs/Q2-PACKED-ACTIVATIONS.md#fresh-complete-model-performance)
include prefill/decode rates and durations. The current baseline profile points
to remaining HC projection/epilogue and activation-conversion costs.

The [raw-F16 HC up/mix fusion](docs/Q2-HC-UP-FUSION.md) passes seven GPU cases
and 19 byte-exact complete buffers. It removes the intermediate gate write/read
and emits the existing half input in the producer. Prefill improves 2.91% over
the fresh packed checkpoint; decode is unchanged. The subsequent
[scalar HC up vector kernel](docs/Q2-HC-UP-VECTOR.md) speeds up its isolated
component 15.22% and the full-model decode 1.16% without model-logit drift.

The subsequent F32 MoE/HC fusion retains the original norm reduction and passes
eight GPU cases with 15 exact complete buffer pairs. Its component is 9.74%
faster; full-model prefill improves 0.92% while decode measures 0.21% lower in
the fresh comparison. Complete samples, durations and the new graph are in
[Q2-HC-MOE-FUSION.md](docs/Q2-HC-MOE-FUSION.md).

The subsequent [paired F32/F16 norm experiment](docs/Q2-HC-NORM-FUSION.md)
passes every saved operator and model replay, but prefill falls from 1294.14 to
1289.12 tok/s (-0.39%) despite 12–16% component speedups. It is not retained as
a performance improvement. Its fresh UD control reaches 1683.84 PP/24.33 TG;
complete timings, the initial rounding failure and graphs are preserved.

Separate [HC down prefetch variants](docs/Q2-HC-PREFETCH.md) retain exact
synthetic outputs but are 0.44% and 7.35% slower in the rotating-weight GPU
microbenchmark. Neither is promoted.

The [n-gram/PLE investigation](docs/Q2-PLE-ANALYSIS.md) exposes a separate
new-input bottleneck hidden by repeated padding: first varied 2K input spends
3,374 ms waiting for Q2 rows versus 169 ms for UD. Q2's row cache holds four
times fewer entries, and sampled Q2 PLE extents are compressed by Btrfs while
sampled UD PLE extents are not. Hashing is below 0.08 ms. This is instrumented
diagnostic evidence; the warm-padding GPU performance deficit remains distinct.
Complete first/repeated results and a graph are retained. The new
[64x64 HC down tile](docs/Q2-HC-DOWN-TILES.md) is byte-exact but 5.93% slower.
The three follow-up scheduling variants also preserve the outputs and regress
component time by 9.03–79.97%; their numerical control failures remain explicit.

The subsequent [PLE I/O/cache comparison](docs/Q2-PLE-CACHE.md) measures about
21x physical read amplification on new Q2 row sets; descriptor-local RANDOM
advice gives no benefit. A 64K-row BF16 cache halves repeated row-gather time,
but complete varied 2K prefill improves only 1.09% and forced decode is unchanged.
All 264 compared model frontiers replay exactly. The extra cache stores 15 MiB
more encoded rows plus metadata; it remains an isolated instrumented experiment.
The report includes the full comparison, graph and retained validation failures.

The [reactive PLE lookahead experiment](docs/Q2-PLE-LOOKAHEAD.md) prepares the
next prompt chunk using a bounded C17 two-buffer flow. Its lifetime, ordering
and cancellation fixtures pass on `.157` in Debug and ASan/UBSan. Original-Q2
8K comparison verifies 432 exact frontiers and 174–187 ms of hidden preparation,
but prefill improves only 0.36% over native (1236.75 -> 1241.15 tokens/s).
This small repeated-input result does not establish a robust speedup or parity;
the qualified runtime remains unchanged. Full samples and a graph are retained.

The [balanced new-input follow-up](docs/Q2-PLE-FIRST-ACCESS.md) measures a
substantial I/O-bound benefit: 8K prefill falls 10.982 -> 7.791 s, **+40.96%**
throughput, with similar observed page residency and physical traffic across
first-position groups. On replay the gain is only 0.57%. All 576 frontiers match.
This is an isolated scheduling result, not controlled identical cold states,
production adoption or warm Q2/UD parity. PLE in the Q2-named model is BF16;
filesystem compression is a separate layer and its causal contribution remains
unisolated. The report includes every prefill/decode sample, graph and CSV.

The [Q2 weight-staging candidate](docs/Q2-STAGED-WEIGHTS.md) passes independent
GPU checks, 62 saved-buffer comparisons and 52.4 million exact synthetic output
values, but its component is 4.94% slower. It is rejected. The subsequent
[paired half-wave decode](docs/Q2-HALF-WAVE.md) preserves all outputs with the
original shared-memory footprint, but shuffle is 1.44% slower and direct row
permute is effectively unchanged (+0.05% time). Neither is promoted; the report
retains the independent checks, all timing samples and the unchanged control.

The [HC coalesced-fetch probe](docs/Q2-HC-DOWN-COALESCED.md) preserves all
outputs but changes component throughput only 0.66%, within the overlapping
sample distributions. No model sweep or runtime promotion follows.

The [packed-Q2 code-reuse probe](docs/Q2-CODE-REUSE.md) retains original code
bytes across adjacent stages. It passes independent GPU checks and exact replay,
but increases component time 2.59%, with an unchanged control at -0.13%.
It is rejected; all samples, graph and closure evidence are retained.

- [Implementation and evidence](docs/Q2-IMPLEMENTATION.md)
- [Audit and source pins](docs/ANTIREZ-Q2-AUDIT.md)
- [Format and storage contract](docs/Q2-FORMAT-CONTRACT.md)
- [Correctness and performance protocol](docs/Q2-VALIDATION.md)
- [Progress](docs/PROGRESS.md) and [third-party provenance](third_party/README.md)

The reviewable change is `patches/gufo-q2.patch`. Given the exact official
archive recorded in `config/gufo-source.json`, reconstruct it with:

```sh
python3 tools/prepare-gufo.py .deps/gufo-f783fedb.tar.gz .deps/gufo-q2-reconstructed
```

The qualification capsule builds the pinned upstream HIP executor and tests;
it is not a replacement for the C17 LIE core or `synapse-lie-bench`. Run the
fixed remote checks with `tools/q2-remote.py`; GPU modes acquire all four known
nonblocking leases and refuse contention. Sources and evidence stay in persistent
project directories. Models are read-only; no conversion, deployment or publication.

Branch `feature/antirez-compat-audit` starts at empty `develop` (`ce3ce59`).
The server/cache branch is separate. Q4, MXFP4 predictor execution, HTTP
integration, concurrency qualification and long-context qualification remain
separate gates. The original Q2 predictor descriptor is understood with MTP off.

The [shared-Q8 focused model plan](config/q2-shared-q8-fixed-model-plan.json)
retains the existing exact2048 Q2/UD references and runs only the new candidate
under the owner’s explicit exploratory authorization. Host gates pass23/23 in
Debug and ASan/UBSan; component numerical rejection remains recorded.

The [completed shared-Q8 model comparison](docs/Q2-SHARED-Q8-FIXED-MODEL.md)
measures1446.083285 PP and25.10338822 TG on the unchanged exact2048 input.
All21 saved Q2 replay files and logits remain identical. Fixed UD parity
remains open; no controls were relaunched and the .157 window is released.

The [retained-composition recheck](config/q2-reaudit-composition-plan.json)
now measures Q8+row reuse at1451.924906 PP/25.14929256 TG and the additional
fixed norm at1452.143206 PP/25.18103518 TG on the unchanged reference.
Only the two new candidates run; historical Q2/UD results are retained.
The first preserves all21 Q2 replay files; the second preserves the previous
norm replay, including its changed logits. Fixed UD prefill parity remains open.
[All samples, comparisons and graph](docs/Q2-REAUDIT-COMPOSITION.md).

The [independent Q8 saved-array replay](docs/Q2-ORACLE-REPLAY.md) confirms a
fixture initialization race:40/40 same-stream outputs match every production
byte, while39/40 legacy cross-stream outputs differ. The independent GPU
arithmetic and15 saved arrays are unchanged. Configure/build/replay exit0/0/0;
84 artifacts verify. The original producer fixture now initializes its oracle
on the same stream; host Debug/ASan pass23/23 each. No model, production kernel
or qualified inference control rerun occurs, and existing PP/TG values remain.

The [original-F16 HC-down comparison](docs/Q2-HC-DOWN-BK256.md) now measures
the bounded port at **1477.969324 PP /25.10545360 TG** on the unchanged fixed
2048 model input: **+2.376% PP versus fixed Q2**, +1.794% versus its saved
Q8+row parent, and **12.327% below fixed UD**. Only this new model runs;
qualified controls are reused. All128 greedy tokens match Q2, while eight
logit files change (maximum matched-history KL0.001732). Strict component
failures remain recorded and independent task quality remains open.
The bounded kernel saves30–33% of projection time and9–13% of complete
producer/projection time; the spilled first version is much slower and retained.
All112 component samples,16 plotted model samples, graphs and source identities
are saved. Initial small-shape FP64 recovery finds native errors roughly half
the library errors. Later unchanged-output BK128/BN64 fixtures recover unrounded
2048 errors: all aligned native cases pass the original limits, library cases fail.
The .157 GPU window is released. Full curves still wait for fixed-point parity.

Two [new BK128 staging candidates](docs/Q2-HC-BK128.md) change only the measured
bounded kernel's launch template. They compile with97/98 VGPRs and zero private
scratch, but actual GPU tests show both are slower than the saved BK256 parent.
Double buffering saves 5.830%/4.417% ordinary/MoE cycle time against its library,
less than the parent's 13.048%/8.827%; no model is selected. All 112 new timings,
graph and 88 artifacts remain. Every new output matches the parent. Unrounded
FP64 checks at 2048 pass for the native kernel and fail for the library under
unchanged limits; 97 ordinary remains slightly outside. Independent model
quality remains open. Host Debug/ASan pass 23/23; the .157 window is released.

Two [wider-token HC tiles](docs/Q2-HC-BN64.md) measure 64-token workgroups
with two wave partitions. They change only the launch template/grid, retaining
original F16 operands and each output's two K16 chains. Both compile without
spills; host Debug/ASan pass 23/23. Both GPU components retain all 112 timings
despite exits 0/0/1. All parent outputs match, but the best normalized complete
cycle regresses 42.973%; no model is selected. Unchanged FP64 limits pass at
2048 for native down and fail for library down; strict byte rejections remain.
Graphs and all samples are saved; the .157 window is released. Fixed-model
PP remains 1477.969324 against UD 1685.777092.

The [current rejected-family recovery audit](config/q2-rejected-recovery-scaled-update.json)
verifies all nineteen original report hashes: fifteen candidate records represent
eleven families, alongside four host/status reports. Five mechanisms already
belong to fixed Q2, five families have new measured compositions, and one has
measured cycle regressions. No selective model integration in that inventory
remains pending. Only shared-Q8
has a confirmed false format-rejection cause. This does not establish nineteen
independent gains or parity; the new selective candidate still needs 12.565%
higher throughput for UD.
The [reconciled recovery explanation](docs/Q2-REJECTED-TEST-REAUDIT.md) shows
the saved complete-model comparison and identifies earlier pending counts as
historical; no qualified measurement is rerun or overwritten.

A [new MoE-only deferred-norm composition](docs/Q2-HC-MOE-DEFERRED.md) integrates
one pending family into the best measured provider. It reuses HC-gate scratch
for scales, with C17 producer/consumer identities and a reconstruction fallback.
Ordinary/Q8 routes remain; no device allocation or stream is added. The numerical
port compiles without private scratch; .157 host Debug/ASan pass 24/24 each.
The frozen plan admits only one new fixed model, retaining prior numerical
rejections and reusing all qualified references. That model now measures
**1496.830907 PP /25.17435733 TG**, +1.276% PP versus saved best parent and
**+3.682% versus fixed Q2**. All128 output tokens match; eight logits files change,
with maximum matched-history KL0.001257 to Q2. Only this new model runs; the
.157 window is released. Candidate PP remains11.208% below fixed UD;
the candidate needs12.623% higher throughput. Independent task quality and
full-curve parity remain open. Every new and saved sample is retained.

A [saved-candidate kernel diagnosis](docs/Q2-FIXED-MOE-PROFILE.md) reuses that
binary and the original2048 input without recompilation or comparator reruns.
Prefill GPU busy is99.639% of kernel span: routed gate/up+down total443.146 ms
and Q8 dense339.606 ms. It prioritizes numerical kernel load/decode work while
keeping reactive concurrency and serving gains separate. Complete stage/kernel/
routing CSVs and a graph are retained. The shortened diagnostic decode does
not replace the fixed pp2048/tg128 result1496.830907/25.17435733; quality and
the complete context-curve target remain. The .157 window is released.

A [grouped Q8 decode/store experiment](docs/Q2-Q8-GROUPED.md) now tests that
diagnosis. Its new operator passes 12 complete output comparisons and saves
2.280% SSM / 1.208% output-projection time, but the original exact2048/tg128
model measures **1495.403157 PP / 25.16620404 TG**, within the saved parent's
sample range. No whole-model gain is observed. All 21 model input/output/logit
files match the parent byte-for-byte. The best measured composition remains
**1496.830907 PP**, against unchanged fixed UD **1685.777092**. The variant and
all samples remain available without promotion; only new candidate runs occur,
no qualified comparator rerun or full curve. The `.157` window is released.

The [selective Q2 tile composition](docs/Q2-SCALED-SELECTIVE.md)
is measured on the saved MoE parent. A C17 selector assigns 64-row down tiles
to large expert buckets only when row reservation does not increase; others
retain 48. Existing numerical kernels and gate/up maps remain byte-identical.
It reuses buffers and retained component evidence. Only the new original fixed
model runs: **1497.606050 PP / 25.15356932 TG**, +0.051786% PP versus parent,
with overlapping ranges. All21 model input/output/logit files are exact to
parent. Actual routing selects64 for28.591105% of rows but reduces total row
reservation only0.400847%. The marginal candidate is retained without promotion;
fixed UD remains1685.777092 and full-curve/independent quality remain open.
The `.157` window is released; complete samples and routing records are saved.

A [new IQ2 shared-F16 stage](docs/Q2-IQ2-HALFSTAGE.md) targets duplicated
half-wave weight conversion in the saved254.797 ms gate/up stage. The producer
uses the same packed add/FMA and ordered K16 consumers read staged halves.
XOR activation layout keeps the expanded BN128 stage at32768 bytes. Local
compilation preserves149 other kernel bodies and has zero private scratch;
larger LDS/register requirements remain a runtime risk. The new fixture has
a literal saved control, ragged/packed output coverage and rotating weights.
The new component preserves81 complete outputs but slows13.640–16.820%.
Its new original exact2048/tg128 model also runs:1465.267121 PP /25.19208710 TG,
-2.109% PP versus parent, with all21 parent replay files exact. No default
promotion follows; source, all samples and graph are retained. The `.157`
window is released. The fixed Q2/UD comparison and full-curve target remain.

A [compact IQ2 half-byte candidate](docs/Q2-IQ2-HALFBYTE.md) keeps one byte per
weight in the existing LDS stage and reconstructs its exact signed F16 bits.
Local assembly removes the consumer half additions, retains rounded half FMA
and ordered WMMA, and preserves LDS/register sizes at widths 48/64/128. Both
encodings pass exhaustive host format checks; the permutation variant uses
fewer instructions while shifts add instructions. Only one new component/model
pair runs with the unchanged fixed comparison. All 81 whole component outputs
and 3,670,016 packed format-word pairs are exact. New model PP 1498.799455 / TG
25.16866636 nominally adds 0.131514% PP versus saved parent, with every parent
replay file exact. The marginal candidate is retained without default promotion
or stable-gain proof. Fixed UD still needs 12.475160% more PP throughput; model
task quality and full-curve parity remain open. The `.157` window is released.

A new [Q8 integer-half pair lookup](docs/Q2-Q8-HALFPAIR.md) starts from that
compact parent and replaces dense Q8 conversion with a generated 256 KiB
device table. Original rounded scale/FMA, WMMA order and stage sizes remain.
Local assembly preserves 149 other bodies; indexed loads increase total
instruction counts despite removing the conversion adds. All 84 launch guards
and the new `.157` Debug/ASan host fixtures pass. All 12 component buffer pairs
are exact; a false coverage failure checks intentionally unused SSM raw cells.
The actual component exit 1 and saved-array diagnosis are retained separately.
Its new original fixed-input model completes at 1114.763382 PP/25.16483410 TG,
a 25.622913% PP regression versus the compact parent, with all 21 parent replay
files exact. The lookup is retained as a measured rejection; the best composition
remains 1498.799455 PP. Qualified controls and the full curve are not rerun.
All samples and a comparison graph are saved; the `.157` window is released.

A new [SSM row128 projection](docs/Q2-SSM-ROW128.md) starts from the retained
compact IQ2 source, halves accumulator values per thread and explicitly sizes
the existing convolution transpose to36KiB. The row grid doubles, so lower
static counts are not a speedup claim. Local compilation preserves156 other
kernel bodies; the new fixture verifies all required raw SSM values and full
convolution outputs at1024/1025/1057/2048 tokens: all24 pairs are exact and all
required values written/finite. Component time regresses86.359829%; its new
original fixed model measures1434.616272 PP/25.16688019 TG,4.282306% less PP
than the retained compact parent, with all21 replay files exact. All samples
and the graph are saved. The measured rejection does not replace the best
1498.799455 PP composition; no qualified control or curve is rerun. The initial
admission helper-path failure and corrected plan remain retained; the `.157`
GPU window is released.

A new [deferred IQ2 raw-prefetch candidate](docs/Q2-IQ2-RAW-PREFETCH.md) keeps
tile geometry and compact staging while moving unchanged expansion to LDS
commit. Local assembly reduces next-free VGPR by5–6 in eight IQ2 bodies,
preserves149 others and keeps LDS/private scratch unchanged. A new full-output
fixture and the unchanged original fixed model comparison are prepared;
no GPU performance, quality or parity claim follows from static counts.

The new [IQ2 raw-prefetch result](docs/Q2-IQ2-RAW-PREFETCH.md) preserves all81
component outputs and reduces synthetic IQ2 time4.407–6.317%. Its original
fixed model measures1505.152258 PP /25.15493858 TG: nominally+0.423859% PP versus
the compact parent, with all21 parent files/logits exact. Retain this new base;
no default/independent quality promotion or full curve follows. Fixed UD still
needs12.000436% more PP throughput. All samples/graphs and original local launch
failures remain. The R2 GPU window is released; no qualified control is rerun.

A new [persistent Q8 mirror experiment](docs/Q2-Q8-MIRROR.md) preserves native Q8 accumulation/decode while preparing GPU F16 dense weights once at upload. The own C17 policy bounds auxiliary allocations to6GiB; expected resident increase is5,348,130,816 bytes. All157 original kernels preserve instructions/operands/resources. New whole-output, scale/code and unchanged2048/tg128 model checks are prepared; performance remains unmeasured. Q4/curve and qualified control reruns remain suspended.

The [Q8 mirror experiment](docs/Q2-Q8-MIRROR.md) completes on .157: all11,534,848 format combinations,66 whole-output pairs and21 saved-parent model files are exact. New PP1472.566824/TG25.18240342 loses2.164926% PP to the unchanged1505.152258 base and adds5,348,130,816 resident bytes. The candidate is retained as a negative storage result without promotion; no reactive gain is claimed. All13 exits0/39 artifacts verify,26+26 host gates pass, and the777-identity/614-group window is released at07:57:20UTC with four free original leases, empty KFD and unchanged model stats. Complete samples and graph are saved; Q4/curve remain deferred.

Two new [compact IQ2 commit variants](docs/Q2-IQ2-SLICE-COMMIT.md) complete on .157:81 component pairs and21 parent model files are exact per variant, but PP1493.182914/1500.783083 regress0.795225%/0.290281% against saved best1505.152258. Allocated VGPR/LDS remain unchanged. All20 runtime exits0/67 artifacts verify;26+26 host tests and103 launcher guards pass. Complete samples and graph are retained, with no old control rerun or promotion. The window releases at08:50:49UTC; best1505 remains unchanged.

A new [whole short-expert IQ2 tile candidate](docs/Q2-IQ2-SHORT-TILES.md) preserves original128/64 routing for other experts and all numerical kernels. Bounded C17 coverage, sanitizer and HIP syntax checks plus105 launcher guards pass;39 guarded GPU pairs and the unchanged2048/tg128 model comparison remain pending. The counted provider emits bounded usage records after timers. Saved best1505 and qualified controls stay unchanged; no Q4, full curve or GPU gain is claimed.

The [whole short-expert48 experiment](docs/Q2-IQ2-SHORT-TILES.md) completes on .157:39 guarded GPU pairs and21 parent model files are exact, but PP1493.009363 regresses0.806755% against unchanged best1505.152258. Actual192 routing records retain45120 short48 descriptors; the original64 kernel already skips nonlive WMMA fragments. All13 runtime exits0/37 artifacts verify and27+27 host gates pass. The818-identity/647-group GPU window is released at09:39:41UTC, with four free original leases, empty KFD and seven unchanged model stat tuples. Source, complete samples and graphs remain retained; no old comparator, Q4 or full curve is rerun.

A new [IQ2 live-store composition](docs/Q2-IQ2-LIVE-COMPOSE.md) applies the retained unread-fragment store predicate to the nominal best1509.852296 compact/four-lane provider. Six IQ2 bodies change and151 stay exact; VGPR/LDS are unchanged, private bytes stay zero and BN128 adds two scalar registers.113 launcher guards and capsule checks pass. The318 historical component artifacts are verified and reused; only a new original2048/tg128 model is planned. Performance and independent quality remain unproven; no qualified comparator, Q4 or full curve rerun.

The [IQ2 live-store composition](docs/Q2-IQ2-LIVE-COMPOSE.md) completes on .157 at1511.097261 PP/25.14684805 TG,+0.082456%/-0.235669% versus saved1509.852296/25.20625148. All21 parent files and nine internal replays are exact. Preserve this marginal composition and its parent; overlapping historical PP ranges do not prove a stable causal improvement. All10 runtime commands exit0/33 artifacts verify, with27+27 host tests and113 launcher guards. The878-identity/696-group window releases at11:27:01.876120UTC, with empty KFD, four free original leases and seven unchanged model stat tuples. All samples/graphs remain saved; historical component/control results are reused without rerun. A new source-only audit identifies unread activation stores in scaled-Q2 down BN48/64 across131 ownership cases; it is not implemented or GPU-qualified. Q4/full-curve work remains deferred and parity is unmet.

A new [scaled-Q2 down live-store candidate](docs/Q2-DOWN-LIVE-STAGE.md) extends unread-fragment store suppression to BN48/64 from the measured1511 IQ2 composition. Local assembly changes only two down bodies, preserves155 others and adds no VGPR/SGPR/LDS/private bytes.477 complete-output pairs, six rotated-weight distributions and one original2048/tg128 model are planned;115 launcher guards and local capsule checks pass. GPU safety/performance remain unproven. Saved Q2/UD/parent comparisons are reused, with no Q4 or curve work.

The [scaled-Q2 down live-store experiment](docs/Q2-DOWN-LIVE-STAGE.md) completes on .157:477 guarded component pairs,21 parent files and nine replays are exact. New PP1506.753016/TG25.15614684 changes-0.287489%/+0.036978% against saved1511.097261/25.14684805; keep the1511 parent and retain the negative result. Component times are nearly unchanged across six distributions. All13 runtime exits0/37 artifacts verify, with27+27 host tests and115 launcher guards. The894-identity/709-group window releases at11:47:01.122226UTC; KFD is empty, four original leases free and seven model stat tuples unchanged. Complete samples/graphs are saved; no qualified comparator, Q4 or full curve is rerun. A separate read-only Q8 ISA review finds that payload loads already use128-bit instructions, so aligned-word reassembly has no demonstrated saving.

The [IQ2 DPP commit experiment](docs/Q2-IQ2-DPP-COMMIT.md)
composes the retained fixed-bound parent with direct quad integer transport.
Static assembly removes eight LDS-backed shuffles and four VGPR per lane;
The completed model yields1582.042649 PP, below retained1587.893545;
113 operator pairs/21 parent files remain exact. Keep fixed bounds and the
unchanged1685.777092 UD target; complete evidence remains available.

The [compact IQ2 table reuse experiment](docs/Q2-IQ2-TABLE-LDS.md) stages3KiB once per
workgroup. BN128 adds19VGPR; model1562.063292 PP regresses1.626699%.
All113 operator pairs and21 parent files are exact; keep fixed-bound1587.893545.
The fixed UD target and all saved comparisons remain unchanged.
