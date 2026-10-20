<!-- SPDX-License-Identifier: MIT -->

## Actual top-10 verifier dispatch — R245b–R250, October19

Original RouterTopK arithmetic is now called once for ready verifier rows2..8,
with C17 metadata admission. The first top-8 predicate was ineligible for the
actual top-10 GGUF and is retained as a rejected integration attempt. The
corrected exact-product numerical/model/launch gates pass. Normal MTP reaches
32.138/33.835/32.423/30.959TG; repetitive110.772/111.133/111.052/111.006TG
at physical2/4/6/8K with PP2048/TG128. All128 AR witness IDs match. Negative
prefill cells and unchanged AR6K variation are retained. Top-k6144→816 calls
and33.951→4.741ms explain the isolated change; global defaults remain OFF.

R250 inspects the corrected executable's IQ2 grouped kernels and the new
profile. Repeated grid/sign reconstruction is present;225.178ms target IQ2
and169.079ms Q2 down remain. An IQ2 fragment-reuse adaptation must retain
ordered integer dots, original scale rounding and per-expert slot mapping.
It is a measured-stage hypothesis, not a new admitted kernel. Full targets,
predictor-history PP overhead and sampled/state/task-quality gates stay open.
See the [complete gate](../../evidence/refactor-e09-v-mtp-corpus-20261018/r245b-topk10-rows-candidate/REPORT.md)
and [ISA/profile audit](../../evidence/refactor-e09-v-mtp-corpus-20261018/r250-routed-source-audit/REPORT.md).

## Shared Q8 verifier dispatch — R239–R243, October19

The complete input-quantize/gate-up-SiLU/middle-quantize/down chain now has an
exact-product numeric gate:84 cases,21 changed-operand graph replays,420 full
stage pairs, guards and discriminating negatives. C17 admission covers actual
Q8 gate/up K2560/M640 and down K640/M2560 rows2..8 outside prefill. The original
host body is extracted once; the exact verifier calls it for the group before
per-row top-k. Native kernels, quantization and routed/epilogue order are retained.
The changed compiled object was requalified; source equality alone was not used.

Matched48-job core walks at2/4/6/8K PP2048/TG128 measure normal MTP
31.957/33.518/32.094/30.714TG (+1.84–2.60%) and repetitive
107.455/107.736/107.799/107.738TG (+7.61–7.95%). All128 retained AR IDs match;
repetitive111/111 accepted. MTP PP small declines and AR4K PP variability remain
in the report. R243 separately verifies selected shared-stage calls and time;
no throughput claim comes from profiles. The candidate stays diagnostic opt-in;
full performance targets, sampled/state/C2/task quality/defaults remain open.
Source and evidence are in `r240-shared-q8-candidate/REPORT.md` under the existing
`evidence/refactor-e09-v-mtp-corpus-20261018/` record. E09.V is still active.


## Router verifier dispatch gate — R233–R237, October19

Existing SmallGemm F16 rows2..8 kernels were present but the exact target
MoePrepare caller projected router rows singly. R234 adds C17 admission for
the actual F16 M513/K2560 shape and groups only that projection before the
unchanged per-row top-k/shared-expert path. The retained parent already stacks
F32 GGUF router/shared-gate tensors into F16; this is not new quantization.
Numeric sources and acceptance/state algorithms remain unchanged.

The rebuilt object differs from the R233 fixture object, so the first binding
failure is retained. R234b links the actual product object and passes84 cases,
seven graph cases and91 full-output pairs. Focused CPU and sanitizer tests
pass3/3 each. R235/R236 pass48 matched original-Q2 core jobs and exact128 AR
IDs: normal MTP31.354/32.690/31.288/30.161TG (+1.35–1.96%), repetitive
99.696/100.026/100.014/100.000TG (+5.45–5.51%) at2/4/6/8K, PP2048/TG128.
Normal PP declines0.014–0.205% and repetitive PP declines0.028–0.289%; all
samples remain visible. AR stays about28TG.

R237 verifies the selected rows4/5/7/8 templates and129x128 grid/128-thread
blocks:6144→816 router calls,90.317→28.939ms (-67.96%). Family/gap deltas
close the device span. Four traces, frozen review0,49 hashes, identical
offline review and external closure pass. The initial local name-only report
selector included other F16 shapes and failed; corrected shape/block selection
and original failure are retained. These are attribution timings, separate
from unprofiled throughput. No hardware bandwidth or occupancy claim follows.
The candidate remains opt-in; full35/116, AR/prefill, sampled/state and
task-quality/default gates remain open. Detailed evidence is in
`evidence/refactor-e09-v-mtp-corpus-20261018/r234-router-rows-candidate/REPORT.md`.

## HC verifier width gate — R227/R230, October19

A selected-path gap was measured: exact verifier admits rows2..8 but the HC weight-sharing plan/templates previously covered2/3 only. Repetitive target4..8 therefore executed scalar row leaves (295.767ms in R226). R227 extends existing exact numerical templates to4..8, not the model algorithm or quantization. Linked fixture and product code objects match;420 cases/1120 full-array pairs/14 graphs pass in R228b. R229 normal32-job exact-ID/cache comparison closes, MTP gains+1.388%4K/+2.111%6K, -0.120%2K/+0.020%8K; AR stable. R230 repetitive16-job comparison measures83.495–83.777 to94.477–94.795TG (+13.15..13.25%), PP within0.09%,111/111 proposals accepted and all128 IDs equal to retained AR. Both windows have independent replay and external closure. R231 separately verifies selected HC4/5/7/8 launches and geometry: target HC295.622→135.357ms, calls24576→3264,49 hashes, frozen review0 and identical local replay. Kernel/gap deltas close the device span. This closes one dispatch-envelope defect, not the full35/116 objective or broader sampling/quality gates.


## R226 attribution closed; R227 HC verifier extension pending — October 19

Two repetitive traces collected, 29 hashes and external closure pass. Frozen reviewer1 is preserved; corrected offline review0 and negative controls pass. Target HC scalar up/down cost295.767 ms of1365.478 ms decode kernels, because shared-HC admission covers2/3 but observed verifier rows are4..8. R227 extends only existing template instantiations/admission; CPU normal+ASan/UBSan3/3 pass, GPU/model qualification pending. No performance or default promotion.

R226 strong `f360a36ee360319eba5eed40a0acae51c1b57ef396372706dce6691476fe70f9`; release `ab8c1e15004061f5b7e8d3f844ed1261d65645e9b2c735ee0e3b3b0fafd73da5`. No owned workload or future grant. Full record: `evidence/refactor-e09-v-mtp-corpus-20261018/r226-mtp-repetitive-attribution/REPORT.md`.


## R225: repetitive guard passes; small timing decrease retained — October 19

Sixteen original-Q2 core jobs pass exact retained AR IDs/cache;39 hashes,
independent replay and external closure pass. Retry0 produces83.421/83.748/
83.723/83.669TG at2/4/6/8K versus83.582/83.817/83.789/83.725 with retry16.
Observed deltas-0.192..-0.066% remain recorded;111/111 proposals are accepted
in every cell. This is a preservation guard, not a speed gain or116 reproduction.
Native retry0 remains an internal diagnostic; task quality/default and the
remaining performance objective are open. R226 attribution will separate
wide target verification, predictor maintenance and gaps. See R225 REPORT.md.


## R224: C1 retry change recovers normal-corpus decode — October 19

All32 original-Q2 PP2048/TG128 core jobs pass exact AR token and cache review;
69 hashes, byte-identical independent replay and external release checks pass.
Same native executable, retry16→0 changes TG27.625→30.888 at2K,
29.931→31.564 at4K,27.116→29.928 at6K and27.877→29.706 at8K.
R190 MTP measured30.929/31.990/29.225/29.184 in the same window.
All slow samples remain retained;8K parent PP variance is not a causal gain.
This repairs a measured part of normal-corpus regression, not the35/116 target
or remaining predictor-prefill cost. Default remains16; R225 repetitive guard
is separately frozen. No task-quality claim. See R224 REPORT.md.


## R222: actual packed HC launches verified — October 19

Four original-Q2 profiled requests pass exact output/cache review; 49 hashes,
byte-identical independent CPU replay and external release checks pass.
Both packed F16 HC cache kernels execute: their combined time falls from
23.685 to 10.443 ms (-55.91%). Prompt kernel/gap deltas close the total device
span delta (-6.712 ms); R221 unprofiled PP improvement remains about 1% at
2K/4K. Decode dispatch is unchanged and native normal-corpus TG remains below
the retained reference. No full-candidate default or quality promotion.
See evidence/refactor-e09-v-mtp-corpus-20261018/r222-mtp-cache-hc-attribution/REPORT.md.


## R221: packed HC cache improves prefill, overall MTP remains open — October19

Forty original-Q2 normal-corpus jobs pass exact retained AR output IDs and
cache contracts;85 hashes and identical CPU replay pass. R219b versus R216
recovers1.041% PP at2K (1532.835→1548.798),1.010% at4K and0.744% at8K.
The6K cell is variable across arms and retained as such. TG is unchanged
within0.05%; acceptance counts are identical. Historical R190 MTP at2K is
1586.497PP/31.014TG; the new candidate is1548.798PP/27.620TG. Default remains
OFF; the overall deficit is not resolved. See the R221 REPORT.md for all
samples. R222 is a separate runtime-attribution diagnostic.

The correct product HIP binding and ISA pass after retaining/rejecting the
first R219 provider, whose macro did not reach the HIP target. Product and
fixture selected-kernel instruction/resource counts match; launch proof is
not inferred from compilation. R220 exact numeric108cases/124reports pass.


## R218 matched normal-corpus result

R216 native sum transport passes exact original-Q2 output/cache equality across40 jobs. Native parent comparison changes TG only +0.114..+0.142%; acceptance is unchanged. This is not a repair of normal-corpus MTP regression. Retained R190 remains the reference. R214 repetitive83TG belongs to R210, not a measurement of R216. R219 is a separate fixed-shape F16 cache preparation hypothesis over the same arithmetic; no controller or context truncation. See R218 REPORT.md for all PP/TG cells and slow samples.


## Current milestone — R214/R215, October19

R214 same R190/R210 binaries on the retained repetitive physical-ID corpus
reach native83.31–83.50 TG versus control40.48–41.06, AR27.95–27.99. All32
jobs and exact IDs pass;111/111 accepted includes copies. This is not the
upstream HTTP116 protocol. PP still regresses3.2–3.4%; R212 normal TG remains
27–30 versus29–32. Default remains OFF.

R215 six normal2K traces preserve exact IDs. Prompt device span grows46.557ms,
including42.751ms full predictor cache preparation; target prompt is unchanged
within1.2ms. Decode span grows476.685ms, reconciled to target+594.077ms,
predictor-101.150ms, gaps-16.239ms and0.004ms overlap correction. Native runs
115 target forwards versus88, with81 singleton forwards and five16-token AR
backoffs. No throughput claim derives from the profiler. Source-compatible
policy is not a calibrated Q2 policy. R216 closes remaining native Q8 sum
transport bindings; no numerical/performance admission is claimed yet.

## Complete native candidate still regresses — R212, October 19

The full native Q8 candidate with prompt lookup enabled passes 32 original-Q2
jobs, exact output/cache review, 69 collected hashes and identical local CPU
review. Same retained R190 control, PP2048/TG128 incremental core walks through
8K, two samples per arm, no profiling. Equal-token aggregate rates:

| Context | Control MTP PP | Candidate MTP PP | Control MTP TG | Candidate MTP TG |
| --- | ---: | ---: | ---: | ---: |
| 2048 | 1585.311 | 1536.781 | 30.928 | 27.587 |
| 4096 | 1504.678 | 1410.563 | 31.967 | 29.905 |
| 6144 | 1492.867 | 1449.082 | 29.217 | 27.084 |
| 8192 | 1482.304 | 1436.600 | 29.195 | 27.848 |

AR TG stays 27.95–27.99. Slow PP samples remain included. Accepted/drafted
counts match R209: lookup does not change this normal-corpus trajectory. The
copied controller curve was calibrated on Q4; suitability for this Q2 executor
is unverified, not a proven explanation of the entire loss. Candidate stays OFF.
R213 prepares the retained R58/R76 repetitive corpus, separately from the normal
corpus and the upstream HTTP benchmark. It is not a 116 TG reproduction.

Strong d0226d0e0e2e4ebf16404ef12910240b96d6cb6fe984797bc19369cce9aa9f0c;
release 9fc7e03e077cd635ff8f6a6bce410d7e0140d706c20275f52e67205fc8420695.
External retirement/KFD/model/registry verification passes. No quality claim or
future grant follows from the numerical pass.




## Grouped-cache throughput remains insufficient — R209, October19

Same retained R190 reference,32 original-Q2 core jobs, normal physical IDs,
PP2048/TG128 through8K, two matched samples per AR/MTP arm. All output IDs and
cache counts pass; local CPU review matches,69 hashes and external closure pass.

| Context | Reference MTP PP | Candidate MTP PP | Reference MTP TG | Candidate MTP TG |
| --- | ---: | ---: | ---: | ---: |
| 2048 | 1582.941 | 1533.264 | 30.964 | 27.549 |
| 4096 | 1508.124 | 1459.139 | 32.011 | 29.872 |
| 6144 | 1432.562 | 1378.259 | 29.238 | 27.075 |
| 8192 | 1481.390 | 1436.386 | 29.173 | 27.852 |

AR remains about27.94–28.00 TG. This candidate is not promoted. Grouped-cache
source/numerical success does not resolve the native controller decode loss.
No same-window stage trace attributes a causal gain. R210 now includes the
remaining donor Q8 scatter/ahead leaves under an explicit native profile; R211
qualifies those numerically before a new complete candidate comparison.
Prompt-copy default/state qualification and task quality remain open.

## Native controller throughput regresses — R205, October19

Thirty-two matched core jobs pass exact output IDs/cache contract and CPU review;
69 hashes and external closure pass. Same R190 control and R202 native candidate,
PP2048/TG128 incremental normal corpus2/4/6/8K, two samples per arm, no traces.

| Context | Control MTP PP | Native MTP PP | Control MTP TG | Native MTP TG |
| --- | ---: | ---: | ---: | ---: |
| 2048 | 1587.777 | 1513.588 | 31.006 | 27.591 |
| 4096 | 1506.269 | 1442.070 | 32.009 | 29.894 |
| 6144 | 1449.966 | 1398.137 | 29.262 | 27.090 |
| 8192 | 1480.144 | 1419.831 | 29.211 | 27.862 |

AR TG remains27.96–28.01. Native candidate stays OFF: numerical success is not
performance admission. The native controller observes fewer accepted drafts and
uses AR backoff; the copied cost curve is not a calibrated Q2 performance result.
R206 restores a concrete missing grouped-Q8 cache dispatch/body, not a promise to
fix native decode. Prompt lookup is still opt-in and must be qualified/connected
before a complete-donor execution claim. Scatter/ahead Q8 leaves also remain
separate source-intake items. No task-quality result or future grant.
Strong7f5ab9ee58ad3828b6552966524ef0d627539bc6457615e6e8c2756e15d395d9;
release043561644425acb3121422ac6e717b39fd5e9d5a1c964272d0110f3e98b6db70.

## Native sampled replay passed — R204, October19

Six original-Q2 fixed sampler profiles complete96 output tokens and201 raw
rows. Three independent CPU replayers produce byte-identical witnesses for
90 neural proposals,49 accepted and15 rejected verifications,15 deferred
corrections and0 eager corrections, including probability/RNG/history checks.
This is unconstrained observed sampling, not task quality, grammar, concurrency
or throughput qualification.217 collected hashes and external closure pass;
strong1a76ae285e6ff2ec8e5ef380a34bee30a986110d6784008f593b68f8e64254da,
release0f20deda3d297605aba8deae73950025cc8e95d137e3c1874f160e808699e043.
R205 measures the frozen R202 candidate against retained R190 with matched
unprofiled core walks; R206 separately repairs the newly identified grouped
Q8 cache dispatch/kernel import gap. R205 binaries are unchanged by R206.
Native candidate remains OFF pending speed and remaining lifecycle gates.


## Native wide-target greedy gate passed — R203, October 19, 2026

The R202 width admission repair passes both original-Q2 core corpus walks:
eight jobs, PP2048/TG128 at2K/4K/6K/8K, all128 output IDs exactly equal to the
retained AR witness. Prefix restore, predictor catch-up and cached token counts
pass. Observed widths are2/3/4/5/7; widths6/8 are not exercised by this corpus.
Twenty-five hashes verify; the independent CPU replay matches remote review0.
Strong f688e68cd9865b8818fa3211ca105c52e976effde83aa74426bdf8cceddd67f2;
release0541a9fbf54e958a76622709b05f1d2b5db1acce6a3ae0ec1b9d7604ab1f771f;
external closure passes. R199 failure remains retained. Cycle traces invalidate
throughput comparisons; neither task quality nor sampled MTP is qualified here.
R204 captures six fixed sampler profiles for independent probability/RNG/history
replay. Candidate/default and E09.V remain open pending that and matched speed.


## Native MTP divergence isolated — R201/R202, October 19, 2026

R201 compares the identical R198 binary and normal2K/TG128 input in AR,
GPU-greedy MTP and host-greedy MTP modes. AR preserves the retained128 IDs;
both MTP routes produce identical output, diverging from AR at index19.
The first speculative cycle already has4 rows. Source inspection finds the
HC scalar/down and grouped-IQ2/single-row-Q2 target routes still restricted
 to2/3 rows, despite native controller capacity8. Device argmax is not the
cause of this observed difference; width-dependent target arithmetic is the
next isolated repair, not yet a proven complete diagnosis.

R201 diagnostic review0 and local replay match;32 hashes and external closure
pass. Strong bebac36dfd0ee5282d500b0e8eda248ab5008942fc1e6129552829254c5d11bd;
release0384e086bb13799f3f468fd9d55c605032f110cb129847798802e23cf1854818.
R202 extends only the existing exact target branches to2..8; the specialized
HC pair kernels remain at2/3 with scalar fallback above them. Seven focused
normal and seven ASan/UBSan tests pass. No new GPU arithmetic/kernel is added.
Provider receipts now bind every C17 MTP policy source/header; R198's manifest
gap remains preserved with its supplemental built-archive oracle receipt.
Model acceptance, sampled replay and matched throughput are still open.


## Native controller model gate failed — R199, October 19, 2026

R199 completes both original-Q2 core walks and all eight PP2048/TG128 jobs,
but the frozen numerical reviewer exits1. Both repeats are deterministic;
the first differences from the retained AR witness occur at generated indices
19/6/28/22 for2K/4K/6K/8K respectively (zero-based). This is not an accepted
native-controller implementation or a performance result. The R198 candidate
remains OFF. Twenty-five collected hashes and independent external closure
pass; a local CPU replay reproduces the frozen review failure.

R201 is a separately frozen three-job2K diagnostic of the same R198 binary:
AR, native MTP device verification and native MTP host verification, with cycle
traces. It distinguishes target/state drift from device argmax selection and
retains any mismatches; no throughput or task-quality qualification is claimed.
The next step is to identify and repair the first divergence before sampled
qualification and a matched performance comparison. E09.V remains open.


## Native adaptive MTP candidate — R198, October 19, 2026

The C17 owner now has an explicit cached-vector policy profile. It preserves
legacy behavior by default, shares the cost interpolation, and ports the pinned
newer C1 cost row, cheapest-width qualification, probe hold and skipped-cycle
accounting. Eight standalone CPU oracle checks pass across legacy/native and
normal/ASan/UBSan: 74,800 length decisions plus snapshot bytes and 6,912 batch
decisions per profile/mode. Five focused CTests also pass in both modes.

The opt-in composition requires the full predictor cache. It selects native
adaptive length, up to seven neural drafts, vector target verification,
non-point-mass sampled proposals and deferred correction. Snapshot restoration
retains the native profile and rejects legacy DS4 runtime header state. The
adapter/core capability already exposes seven drafts/eight output tokens; no
public CLI option is added. Physical multi-session MTP remains serialized and
unqualified, despite the CPU batch-policy parity. This is source/CPU evidence;
GPU lifecycle and matched normal/repetitive throughput are still pending.
R197's measured prefill deficit and OFF decision remain in force.


## Full-cache matched core result — R197, October 19, 2026

All eight unprofiled walks /32 original-Q2 core jobs complete, with two samples
per AR/control-MTP/candidate-MTP/candidate-AR arm in mirrored order. Exactly
2048 new prompt tokens and128 generated tokens per point, RAM8GiB prefix
reuse, no SSD or profiler. All greedy output IDs match across all arms.
Remote review and independent local replay agree;69 hashes and external
owned-process/KFD/model-stat/registry closure pass.

| Physical context | MTP control PP | Full-cache PP | PP delta | MTP control TG | Full-cache TG | TG delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 1583.481 | 1517.127 | -4.190% | 31.010 | 31.360 | +1.126% |
| 4096 | 1507.140 | 1442.093 | -4.316% | 32.000 | 32.860 | +2.688% |
| 6144 | 1439.226 | 1433.557 | -0.394% | 29.250 | 32.015 | +9.453% |
| 8192 | 1480.678 | 1421.511 | -3.996% | 29.206 | 29.884 | +2.322% |

Rates are ratios of summed tokens to summed phase time for the two samples,
not an average across context depths. AR TG stays27.92–28.00. AR PP changes
-0.16% to-0.25% except6K(-1.78%);6K control samples1498.79/1449.98 versus
candidate1442.39/1453.12 show material variation. Do not attribute that AR
cell to predictor work, which is not selected for AR. MTP6K PP controls also
vary1421.50/1457.40. Slow samples remain included.

Predictor acceptance changes reproducibly:40/86 to41/85 at2K,43/83 to46/83
at4K,34/93 to42/85 at6K,35/92 to37/89 at8K. The full-cache candidate is
functionally qualified, but **not admitted as the default**: it retains a
roughly4% MTP-prefill deficit in stable cells. Native controller/width/sampled
integration remains open. This run does not measure the repetitive corpus,
task quality, or the complete newer donor circuit. Next work must retain the
correct cache and attribute its added prefill work, then qualify the complete
controller/verification path before another overall normal/repetitive comparison.

[Raw rates](../../evidence/refactor-e09-v-mtp-corpus-20261018/r197-mtp-cache-performance/rates.json)
and [decision](../../evidence/refactor-e09-v-mtp-corpus-20261018/r197-mtp-cache-performance/decision.json).


## Full-cache engine continuation — R193–R195, October 19

R193 qualifies PP2048 capacity and exact cache replay, but its raw Executor
fixture does not cover the core's saved-prefix continuation. R194 exposes that
integration gap: candidate 2K succeeds, then 4K correctly refuses an unconsumed
predictor frontier. C17 `feed` had an unconditional `!prefill` catch-up filter.
Pinned donor `Session::Feed` catches up before every chunk with history.
R195 binds that behavior through `lie_qwen_session_execution.mtp_prefill_cache`
only for the full-cache candidate. Tests cover chunk boundaries, imported-prefix
state, no-op exact reuse, catch-up refusal before target publication, and reset
recovery. Real core snapshot restoration remains a separate GPU gate. No
frontier guard, target arithmetic, predictor kernel, or default is relaxed.


# Qwen Q2 MTP: Gufo kernel and execution-path compatibility

This is an E09.V source/descriptor audit, not another roadmap or a speed
qualification. The initial r64 audit described the r59 provider. The table
below now also records the later reduced-head qualification and the r91
lookup candidate build. R110 completes the pinned device-leaf import and its
C/HIP bindings before any subsequent GPU/performance test. An imported or built
path is not a measured path.

Official Gufo was fetched independently from
`https://github.com/gufo-org/gufo` at
`a38917ab986c57f17c97b512f9ed985935f9116d`. Its 93 reviewed Qwen source/test
and documentation files, the MIT license, per-file hashes and read-only GGUF
descriptor capture are retained in
[`r64-gufo-source-audit`](../../evidence/refactor-e09-v-mtp-corpus-20261018/r64-gufo-source-audit/).
The selected LIE provider still derives from the independently pinned
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`; this review does not silently
upgrade it or introduce an external runtime dependency.

## Predictor stage diagnosis — R187/R188, October19

R187 uses the R184 binary on original predictor weights with fixed synthetic
hidden rows. Normalized/fused inputs are exact for8/9/32/33 rows. At8 rows,
attention output is exact; the first observed difference follows the FFN
(max hidden absolute difference4.77e-7). At9/32/33 rows, attention already
changes (max3.27e-3/2.00e-3/4.40e-3). These trace points are stage boundaries,
not a proof that attention arithmetic itself is responsible. All28 stage
reports and13 artifact hashes are retained; workload/review/closure pass is
only a complete diagnostic. R186 numerical failure remains open.

The selected LIE small GEMM has scalar-only F16 HC down/up specializations
absent from the pinned newer donor's generic SmallGemm dispatch. R188 tests
bypassing those specializations **only for predictor cache-producing HC**;
normal target, FFN/head and Q8 routes stay unchanged. R189 passes the unchanged10-case
original-weight exact replay gate: all candidate IDs/logits match, full/KV-only
and every chunk width.19 state refusals, valid/invalid snapshot restoration,
recursive continuation and rewind/reset checks pass. This identifies a
sufficient repair for the measured cache inconsistency; it does not prove
all traced intermediate states match.13 hashes and independent external
closure pass. No throughput claim yet. The generic HIP numerical body is
reused through an owned C ABI; target and FFN/head dispatch are unchanged.

R191 matched throughput attempt stops before candidate output: PP2048
flattens hidden projection into8192 rows, beyond the old `max_q8_cols` scratch
estimate. Original Q2 HC mixers are F16, so that estimate need not include
HC*hidden. AR/control arms finish; candidate/reviewer1 are retained.30 hashes
and external closure pass. R192 allocates the maximum of the existing tiled
requirement and the flattened MTP hidden requirement, records that actual
capacity, and uses it in the guard. C17 checks padded row overflow; numerical
algorithms are unchanged. The extended gate includes a real2048-token trunk
prefill and predictor catch-up before another performance attempt.

## Predictor cache replay candidate — R184/R185, October19

R184 ports the pinned donor known-hidden `kv_only` body, invariant predictor
projections and explicit residual validity as one opt-in candidate. C17 owns
cache-span/position admission and residual validity rules; HIP prepares K/V
with zero query heads. Prefill fills predictor history, while cache-only calls
cannot publish a recursive residual. Forward, batched predictor calls, heads,
rewind/reset and snapshot validation use the same validity contract. Snapshots
use version5 and the candidate numerical identity includes the recipe hash;
old SSD entries cannot silently cross this variant.

Three focused CPU tests pass in Release and ASan/UBSan. The provider and shared
bench/server/capture product link. The first product configure inventory
failure and the initial model-fixture HIP/header compile failure remain saved;
corrected retries pass. Provider build peak CPU91.625C is below the98C guard.
R185 passes210 synthetic GPU cases: KV-only/full-head output bits match across
rows1/2/8/31/32/33/65, dimensions64/128/256, chunk1/8/9/32/65 and both prefill
flags. Guards, immutable inputs, scalar no-rotation RMS/V checks and210 deliberate
corruption detections pass.13 collected hashes and external closure verify.

This qualifies the prepare operation only. R186 original-weight qualification
fails at the second replay: chunk8 versus serial chunk1 changes candidate
bits. The first serial case passes; snapshot/rewind checks are not reached.
Workload/review1 are retained,13 hashes and independent external closure pass.
The candidate remains OFF. Intermediate-stage attribution is the next gate;
no throughput run is admitted from this failed result. The
DS4 controller, neural width and sampled proposal policy remain unchanged;
this candidate does not close the complete-import audit below and is not a
default promotion. [Source/host/build evidence](../../evidence/refactor-e09-v-mtp-corpus-20261018/r184-mtp-cache-replay/)
and [synthetic qualification](../../evidence/refactor-e09-v-mtp-corpus-20261018/r185-mtp-cache-numerical/verification.json).

## Whole execution circuit re-audit — R182/R183, October19

**The complete MTP execution import is not closed.** The earlier census of27
owned device leaves remains valid in its device-source/qualified-launch scope;
it is not evidence that the newer Gufo host algorithm and predictor state were
imported together. R182 rehashes all93 independently retained donor files and
compares the actual R170 provider used by R171/R177 products. No GPU or model
payload is accessed by this audit.

| Boundary | Independently pinned Gufo a38917ab | Selected LIE circuit | Consequence / remaining correction |
| --- | --- | --- | --- |
| Neural width/controller | Up to7 drafts, adaptive conditional history, probes and16-token AR backoff | `Ds4MtpVector()` is hardwired true; adapter caps total neural rows at3 for greedy and2 for sampled, then selects DS4 policy | Imported native controller is bypassed. CPU all-accepted witness reaches7 native drafts versus2 selected; rejected witness enters native backoff while DS4 continues drafting. This is not a measured TG attribution. |
| Predictor prompt K/V | Known prompt successors populate predictor K/V; `kv_only` avoids attention/FFN work that cannot affect persistent K/V | `LazyMtpPrefill()` is hardwired true; position advances to final prompt row while earlier predictor cache stays zero-filled | Predictor history differs. Port cache-only preparation and invariant `DenseBatch` projections together, then measure PP and conditional acceptance; do not fix PP by omitting predictor history without identifying the algorithm difference. |
| Predictor residual/state | `residual_valid`, rewind/write invalidation, snapshot field validation and guarded recursive carry | Older residual/snapshot contract plus DS4 pending-parent guards | Missing donor contract, not yet an isolated runtime corruption finding. Port through rewind, rollback, restore/retry and cancellation before widening recursion. |
| Sampled proposals | Neural candidate sampling with independent cycle proposal RNG and full-target correction | Selected DS4 point-mass proposals | Different proposal algorithm; imported sampling bodies alone do not connect the donor policy. Distribution, penalties, grammar and seeded-state qualification remain. |
| Prompt lookup | Automatic request-local donor copy rule | Internal opt-in `LIE_QWEN_MTP_PROMPT_LOOKUP`; existing qualified copy path can reach8 rows | The3-row neural cap does not mean the copy path is capped at3. Close existing copy/state gates before automatic default selection. |
| Versioned cost policy | Refreshed C1/d0 cost row for invariant MTP cache projections; physical-batch cheapest-width qualification, probe hold and `SkipCycle` | Original f783fedb C17 table/batch policy | Per-session comparisons match the old reference but differ from the newer donor in137/74,800 diagnostic decisions. This curve is bypassed by the currently selected DS4 branch, so this is not its demonstrated slowdown cause. |

The original assertion test passes74,800 comparisons against the selected base
in both normal and ASan/UBSan modes. Against a38917ab it aborts with actual
exit-6; those failures are retained. A separate non-aborting diagnostic runs all
74,800 decisions in each mode and reports the137 differences. Its successful
execution is **not** a donor-parity pass. The initial diagnostic C/C++ linkage
failure is also retained. See [findings](../../evidence/refactor-e09-v-mtp-corpus-20261018/r182-mtp-import-circuit-audit/findings.json),
[source witnesses](../../evidence/refactor-e09-v-mtp-corpus-20261018/r182-mtp-import-circuit-audit/complete-v2/source-witnesses.json)
and [CPU result](../../evidence/refactor-e09-v-mtp-corpus-20261018/r182-mtp-import-circuit-audit/complete-v2/result.json).

Simply removing the3-row cap is insufficient: the current exact short HC
projection and optimized grouped-gate contracts cover2/3 rows. Wider copy
execution exists, but its different HC reduction and wider neural/sampled
state need their own numerical/quality and rollback gates. Disabling DS4 alone
also enables the exact-serial fallback and its one-draft cost cap. The next
coherent correction must connect predictor K/V, validity, policy, admitted
verification rows and restore together; no new provider/default has been
selected by this source audit.

### Full-model types, waves and specialization priorities

R183 uses the existing complete1,256-tensor descriptor capture, not a model
payload read:337 Q8_0,298 F16,472 F32,2 BF16,96 IQ2_XXS,48 Q2_K,2 Q4_K and
1 MXFP4. The latter three predictor tensors are outside the Q2 trunk format.
BF16 includes token embedding and the large disk-backed PLE table; its stored
bytes are not bytes read per token. Activations/state are separate typed
contracts. A wave has32 threads on this target; quantization belongs to its
operands, not to the wave itself.

| Reached family | Observed waves/block in R173 | Relevant specialization |
| --- | ---: | --- |
| Q8 vector, scalar/gated and2-row verifier |1| Actual K640/2560/6144 and M128/512/640/2560/13312/16384/248320; input rows1..8, reuse original codes/scales without changing quantization/reduction |
| Q8/F16 prefill GEMM |8, with distinct16-wave HC-fused form| Actual BM/BN/BK, pipeline stages, shared input preparation and epilogue live registers;248-VGPR forms warrant ISA/resource review, not an assumed occupancy verdict |
| HC short paired down / up-mix |16 /8| Long-K down versus short-K up; preserve their distinct scalar trees; wider neural rows require explicit qualification |
| Small F16 projections / F32 router projection |4 /16| Role/dimension and input-row specialization, not a dtype-only dispatch |
| GDN recurrent / prefill row split |4 /8| Recurrent state order and row layout; independent numerical/state gate |
| BF16 embedding / norms / router selection |8| Exact gathers/widening and stable ties; embedding arithmetic is a small measured stage |
| Attention and residual WMMA prefill |8| Preserve masks, tails, split state and the currently qualified attention contract |

These are wave counts **per block**, not total device occupancy. Many independent
blocks execute; one wave/block is not proof of an idle GPU. The Q8 WMMA vector
alternative uses8 waves but selects9..48 input rows for its supported shapes;
ordinary neural verification currently has2/3 rows and does not select it.

The retained2K MTP trace attributes1365.574ms(36.277% of decode kernel time) to
Q8 two-row projection,354.992ms to plain singleton Q8 and99.486ms to gated
singleton Q8. Total Q8 vector share is about48.4%. Paired HC down/up-mix total
558.498ms(14.84%). Prefill is a different window and kernel mix: routed experts,
Q8/F16 GEMM, HC materialization and GDN all matter. These profiled intervals are
not unprofiled tok/s and are not a current AR-only profile. Every observed symbol,
launch geometry, wave count, duration, VGPR/LDS/scratch field is retained in
[2K CSV](../../evidence/refactor-e09-v-mtp-corpus-20261018/r183-whole-model-wave-audit/kernels-2048.csv)
and [8K CSV](../../evidence/refactor-e09-v-mtp-corpus-20261018/r183-whole-model-wave-audit/kernels-8192.csv).
The older15-step AR trace remains explicitly historical.

The indexed `kernel-specialization` skill's Hipfire D01/D02/D03, H01/H02,
U02/U03 and E05 proposals are source guidance, not imported gains. R183 verifies
the indexed dossier hashes before using them. Priorities are: complete the MTP
circuit; specialize dominant Q8 AR/few-row forms; price Q8 prefill/HC live state
and materializations; then act on GDN/gather/router/attention by measured cost.
R181's2/4/8 output-row wave-group trial passes128 numerical cases twice but
does not improve dominant shapes, so it remains unlinked. Logical large-Q8
weight streaming around225..230GB/s is not a physical bandwidth ceiling.

Targets remain2300 PP and at least37 AR TG.35 mixed/116 repetitive MTP are
references at AR27, **not fixed final targets if AR improves**. Keeping those
same ratios at AR37 would mean about48/159 TG; that is a conditional objective,
not a prediction. From R1752K,2300 PP requires about31.2% less prefill time and
37 AR TG about24.4% less AR time. Wave counts alone cannot establish those
savings. [Ordered specialization plan and limits](../../evidence/refactor-e09-v-mtp-corpus-20261018/r183-whole-model-wave-audit/specialization-plan.json).

## Actual embedded predictor

The original Q2 GGUF's descriptors identify 1,256 tensors, 49 blocks and one
embedded predictor at block 48. Hidden width is 2,560, HC width is 10,240,
there are 512 experts with 10 selected, and the vocabulary has 248,320 rows.
Only the header and tensor descriptors were read on `.157`: no weight
payload, complete model hash, GPU client, inference or build was used.

| Reached tensor group | Actual GGUF dimensions, innermost first | Storage | Compatibility consequence |
| --- | --- | --- | --- |
| Predictor Q / K / V | `[2560,12288]` / `[2560,512]` / `[2560,512]` | Q8_0 | The Q2 filename does not exclude the donor's Q8 projection family. |
| Predictor attention output | `[6144,2560]` | Q8_0 | Preserve the shape/row-count dispatch and stream contract. |
| Predictor indexer Q / K | `[2560,512]` / `[2560,128]` | Q8_0 | Q8 operator reuse is applicable here too. |
| Embedding/hidden projection `nextn.eh_proj` | `[5120,2560]` | Q8_0 | Keep the existing split-view binding and shared weights. |
| HC down / up | `[10240,320]` / `[320,10240]` | F16 | Geometry and the floating-point family are reusable; these are not Q2 weights. |
| Shared experts gate / up / down | `[2560,640]` / `[2560,640]` / `[640,2560]` | Q8_0 | Reuse the corresponding Q8 family with the actual caller. |
| Routed predictor experts gate / up | `[2560,640,512]` | Q4_K | Reuse/adapt the Q4 family, preserving original decoded weights. |
| Routed predictor experts down | `[640,2560,512]` | MXFP4 | Needs the existing MXFP4 storage decoder, not a raw Q8 or Q4 pointer cast. |
| Shared vocabulary head | `[2560,248320]` | Q8_0 | The reduced proposal-head optimization is directly relevant. |
| Shared token embeddings | `[2560,248320]` | BF16 | Preserve BF16 embedding loads. |

The tensor byte spans independently corroborate Q8_0 at 8.5 bpw, Q4_K at
4.5 bpw and MXFP4 at 4.25 bpw for these large tensors. Spans include padding;
the final tensor's trailing file span is not treated as its payload length.
This does not independently inventory the published Gufo sidecar file.
Compatibility is established against the donor source's typed operator
contracts, rather than claiming byte identity of two model files.

The neural predictor is one block. Target verification still executes the
complete trunk, including the Q2 model's other storage formats, recurrent
state, PLE history and rollback. Matching predictor dimensions therefore
supports kernel reuse but does not by itself qualify multi-row trunk
verification or its numerical/state contract.

## Ownership and runtime completion clarification (R136–R155)

The thirteen dedicated/selection/vocabulary bodies have owned C/HIP bindings.
R144 now also extracts all fourteen shared sampling bodies into
`kernels/hip/sampling.hpp`: every body is byte-identical to the independent
pinned donor. `sampling.hip` uses C17 parameters, borrowed workspace views and
launch plans. The provider's old `sample.hip` contains no device bodies and
forwards its existing callers through five owned C ABI entrypoints. No new
sampler policy or probability arithmetic is selected by this extraction.

R146 passes two C17 routing/resource tests normally and with ASan/UBSan.
R147 actual adapter-to-C recording tests pass normally and with ASan/UBSan,
including complete field/pointer projection and error mapping. R148 full
provider libraries compile. Product R149 rejects a duplicate dispatch-list
entry; the failure and strict verifier are preserved. The canonical list now
has363 unique entries; corrected R153 provider and R154 bench/server/capture
builds pass. Defined-symbol audits find all27 reviewed kernels and all five
shared C ABI entrypoints in every product. All1032 composed-source hashes verify.
See the [current link audit](../../evidence/refactor-e09-v-mtp-corpus-20261018/r144-shared-sampling-port/complete-27-product-audit.json).
R151 builds the reference/owned996-case GPU fixture. R155 passes all996 cases
and5346 exact expected reference/owned launches across14 shared families,
including guards/input integrity and a one-bit comparator corruption detector.
15 collected hashes and independent external closure pass. No throughput or
original-model quality claim follows.
The initial Werror indentation and missing private fixture include failures
are retained rather than counted as passes.

The FP64 penalty caller source recipe uses the selected `RequestSampler`
facade, conditional histories and C17 bounded packet/resource/drain control.
R138 normal3/3 and ASan/UBSan3/3, R140 actual-source syntax, corrected R141
provider and R142 products pass. The initial R139 legacy-sampler type mismatch
is preserved. R156 now proves original-Q2 penalized selection: eight AR/MTP greedy jobs
retain128 IDs per input/policy, width2/4/8 and rejected chains,216 shared
batched argmax and109 of each FP64 leaf.74 hashes and external closure pass.
This is bounded greedy launch/rollback evidence; full sampled/resume/C2/
cancellation and performance admission remain open. The existing legacy generic-sampling workspace SDK allocator
is isolated in the adapter and is explicitly separate resource-owner debt;
its presence does not put the fourteen numerical bodies back in the provider.
No further benchmark precedes complete source/runtime wiring and qualification.

## Present code versus missing paths

| Donor source/function | Current reached LIE boundary | Audit result |
| --- | --- | --- |
| `kernels/rocm/kernels.hip.cpp`: `MtpHiddenKernel`, `MtpAddEmbeddingKernel` | `kernels/hip/qwen_flash/mtp_hidden.hpp`, launched through the C token plan | Already owned and identical after whitespace normalization. Copying them again adds no new algorithm. |
| Same file: `ArgmaxPartialKernel`, `ArgmaxFinishKernel`, `GatherArgmaxCandidatesKernel` | `kernels/hip/selection.hpp` and selected C/HIP bindings | Already owned and identical after whitespace normalization. |
| Same file: `MtpCandidateTileKernel` / `MtpTopCandidates` | `kernels/hip/selection.hpp`, `selection.hip`, C17 top-K plan | Imported and connected through `lie_hip_topk_candidates`; this does not establish that the current point-mass proposal route launches top-K. |
| Same file: `MtpHiddenVec4Kernel`, `MtpAddEmbeddingVec4Kernel` | `mtp_hidden.hpp` and existing C/HIP hidden/embedding callers | R110 imports the exact donor bodies. C17 plans select Vec4 only for divisible dimensions and the HIP binding checks every data pointer for 16-byte alignment. Scalar fallback remains. Build/launch/numerical/performance evidence are separate. |
| Same file: `PenaltyArgmaxPartialKernel`, `PenaltyArgmaxFinishKernel` and their FP64 reductions | `selection.hpp`, `lie_hip_penalized_argmax`, C17 plan and borrowed penalty records | R110 imports the exact device bodies and exposes the complete two-pass launcher. Sorted history and seven-row offset capacity are explicit. R136–R142 connect the conditional selected-sampler caller and C17 packet/drain ownership; R153/R154 build/link it. R156 now proves actual penalized selection and128-ID greedy AR parity on two workloads; full sampled/state admission remains separate. |
| `draft_vocab.hpp`; `DeviceModel::SetDraftVocab`; `Executor::DraftLogits` / `MtpHead` | C17 request-local vocabulary plus owned mask/gather/remap leaves | Imported, linked and qualified at r67/r75–r79; automatic for the supported `--mtp` route since r81. Full-head fallback and full-vocabulary target verification remain. See [head qualification](MTP-GUFO-HEAD-2026-10-18.md). |
| `prompt_lookup.hpp`; `Session::AppendLookup`, `PrepareDecode`, `FinishDecode` | Qualified DS4 cycle still uses neural proposals; opt-in candidate binds C17 lookup | R88/R89 qualify matching and host state. R90 adds copy-aware prepare/commit and candidate Session/v15/retry binding. R91 provider, bench, server and capture builds pass; r92 frozen original-model diagnostic is separate. Sampled/state and wider GPU verification remain open. See the [cycle receipt](validation/refactor-e09-v-prompt-lookup-cycle-2026-10-18.json). |
| `ngram.cpp`: `ReserveGather` and reusable gather scratch | Existing LIE PLE preparation/owner boundary | Review/adapt the allocation delta without changing hash, first occurrence, I/O order or decoded values. This PLE table is distinct from prompt lookup. |
| Donor executor's multi-row verification and rollback | Causal target verifier and C17 prepare facts | Native candidate now covers2..8 target rows; R203/R204 qualify observed normal greedy/neural sampled execution and R208 cache state. Prompt-copy, wider sampled/state and task-quality gates remain separate. |
| `mmq/mmvq.hip.cpp`: Q8 grouped grid, reduce-scatter, ahead20 | `vector.hip`, C17 legacy/cache/native profiles, native DenseBatch and Q8 adapter | R206/R210 copied bodies and callers bind in the product; R207/R211 exact GPU numeric gates pass. R209 grouped-cache-only candidate still regresses; R212 full native/copy milestone pending. Scalar/ahead final reduction retains LIE shuffle transport; no complete donor ISA equality claim. |

### Complete pinned device inventory (R110)

[`qwen-mtp-kernels-port.json`](../../third_party/gufo/qwen-mtp-kernels-port.json)
records thirteen directly MTP-related and selection/vocabulary device leaves:

- Hidden state: scalar and Vec4 copies.
- Embedding addition: scalar and Vec4 additions.
- Plain argmax: partial and finish; selected-candidate gather.
- Penalized argmax: partial and finish, preserving FP64 comparison arithmetic.
- Candidate selection: the tiled top-candidate kernel.
- Reduced vocabulary: mask, gather and ID remap.

Every recorded arithmetic body matches the independently fetched donor after
whitespace normalization. All thirteen now have owned C/HIP launch bindings.
The two new Vec4 bodies are reached by the existing model caller whenever its
alignment/shape contract allows them; no diagnostic environment switch is
needed. The two penalty bodies now have a conditional model caller; actual original-
model selection now has R156 greedy evidence; wider state admission remains pending. The audit distinguishes this gap
from missing kernel source rather than calling unused code a completed runtime
port. Generic GEMM, attention, HC and MoE remain shared numerical families; importing
these leaves does not replace the model or change its storage formats.

The audit also independently fetches the donor's shared
`src/models/qwen/hip/kernels/sample.hip` at the same pin. Its complete SHA256,
`030d20e4498b4e5c83696cb3105f5433f8c45bdabecbdd2d1d4105e1437627aa`,
is identical to the file already compiled in the retained provider. All fourteen
shared sampling kernels are present, including `ScatterDraftProbabilitiesKernel`,
`LinearSpeculativeSamplingKernel`, the four speculative segment leaves,
`SortedSpeculativeSamplingKernel`, plain and batched argmax. No extra sampling
kernel copy was needed at R110. R144 subsequently extracts all fourteen exact
bodies into the owned HIP module; R153/R154 compile/link the forwarded C ABI.
The legacy SDK workspace allocator remains isolated adapter debt. The per-body
comparison is in `r110-mtp-kernel-import/shared-sampling-audit.json` under the
existing evidence campaign. Together the census covers thirteen dedicated/
selection/vocabulary leaves and fourteen shared sampling leaves. Presence and
compilation do not imply that every sampler policy currently selects them.

R113 compiles the complete HIP provider and R114 links bench, server and capture
successfully with the unchanged strict350-file source guard. All27 compiled
kernel symbols are inventoried in the
[import receipt](../../evidence/refactor-e09-v-mtp-corpus-20261018/r114-complete-import/result.json).
The actual-dispatch recorder passes3,840 comparisons normally and under
ASan/UBSan, including all data-pointer alignment fallbacks, partial vector tiles,
odd dimensions and FP64 scratch/offset metadata. These are host launch checks,
not device arithmetic tests; LeakSanitizer is not qualified under ptrace.
The import has no new GPU run or performance result.

This closes device-source intake at the reviewed pin, not all donor host or
execution-state work. Reusable PLE gather scratch, shared GPU qualification,
penalized-verification model/state qualification, sampled wide rejection and
restore/retry/C2/cancellation qualification remain open. The later R119/R120 credit experiment has bounded greedy/performance
evidence; its wider state/default gates remain open.

The remaining penalized-verification caller is concrete: donor
`Executor::GreedyMtpPredictions` at the same pin accepts sampler and draft spans,
prepares sorted per-row conditional history using `WithoutConstraint`, and
passes eight offsets for at most seven verification rows. LIE's current caller
accepts only the prediction span and selects the existing policy fallback.
The imported FP64 kernels do not close this host/state gap. Integration must
preserve C17 ownership of bounded penalty packets, scratch and uploads; account
capacity and drain even after failed download before retiring upload memory.
Do not copy the donor's unaccounted mutable allocation owner into the core.
Then qualify repeat/frequency/presence combinations, ties and grammar handling,
row history, cancellation and failure retirement against the existing policy.
This is the existing E09.V penalized-caller checkbox, not a new roadmap. No new GPU test or benchmark
was started before this import completed. Numerical parity and actual launches
must be checked before attributing a throughput change to these leaves.

The reduced head scores 98,304 prefix rows plus a 1,024-row table instead of
248,320 full-head rows. At this Q8_0 row width the logical weight payload is
675,430,400 bytes for the full head versus 270,172,160 bytes for all reduced
rows, about 60% fewer head bytes per neural proposal. The prefix is a view;
the request table's weight payload is 2,785,280 bytes. These are byte counts,
not measured speed gains. Preserve special tokens, history-driven table
selection, generic full-head fallback, typed allocation/accounting and the
full-vocabulary target acceptance distribution.

For perspective, the historical r55 trace charges only 1.611 ms to all MTP
hidden leaves in that MTP decode. That trace used the older r49 product and
is not a current-product profile. It gives no basis for attributing the
large current gap to the small vector-copy leaves alone. Re-attribute the
matched current product before numerical optimization.

## What the published 116.94 tok/s establishes

[Gufo's benchmark](https://github.com/gufo-org/gufo/blob/a38917ab986c57f17c97b512f9ed985935f9116d/docs/models/qwen3.8-flash-next/BENCHMARKS.md)
reports greedy HTTP repetition, UD-Q4_K_XL plus a shared-Q8_0 predictor,
approximately PP2048/TG128, adaptive MTP and the PR #613 lookup/PLE follow-up.
The reviewed source can bypass the neural head when a greedy copy supplies
the chain. Sampled requests keep a neural proposal first and require a longer
match; copied proposals use a point-mass proposal distribution.

The [donor quality record](https://github.com/gufo-org/gufo/blob/a38917ab986c57f17c97b512f9ed985935f9116d/docs/models/qwen3.8-flash-next/QUALITY.md)
also retains request-local matching, snapshot compatibility version 18,
complete AR-equivalent outputs and a measured burst-gap limitation. It is
evidence that more than a predictor kernel is involved. It is not an ablation
that assigns every part of the 116.94 result to lookup or to any one kernel.

LIE r58 measures roughly 35.7–36.2 tok/s on its own near-periodic physical-ID
walk. That input and front end differ from the donor HTTP benchmark. The
gap motivates the port; it is not a matched speed ratio or a reason to
discard reusable kernels because the trunk is Q2.

## Integration and qualification boundary

Continue within the existing E09.V middle-regime item: bring the compatible
proposal-head and lookup execution structure into the shared C17 ownership
and scheduling path, with numerical work in HIP. Preserve exact target
acceptance/residual correction, history/RNG, EOS, masks, PLE/recurrent state,
cancel/close retry, session isolation and prefix/snapshot restore. Do not
replace the selected C17 core by the newer provider's C++ session owner.

Then qualify fixed-operand leaves and full target rows, seeded sampled
correction and rollback, C1/C2 plus bench/HTTP/restore/cancellation, followed
by a frozen matched AR/MTP/MTP/AR walk at physical 2/4/6/8K,
PP2048/TG128/cache0. Keep ordinary and repetitive inputs separate and report
PP and TG separately. No 116 tok/s promise or performance promotion follows
from source compatibility.

The donor lookup and vocabulary host tests each pass normally and under
ASan/UBSan. These are independently built donor host tests, not LIE product
integration or model inference. LeakSanitizer was disabled in this ptrace
environment; no leak qualification is claimed. E09.V and phase E stay open.
