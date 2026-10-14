<!-- SPDX-License-Identifier: MIT -->
# Roadmap to Kyojin-class GLM-5.3-Flash throughput

This roadmap translates Kyojin's measured GLM rates and source techniques to
LIE's **original antirez Q2 GGUF**. It treats prefill (PP), one-token
autoregressive decode (AR TG), and speculative MTP decode as separate targets.
Kyojin's EXL3 unpacking, tensor layout, expert quantization and measured
throughput are not assumed to transfer unchanged. Its scheduling, tiling,
weight reuse, shape selection and speculative execution are hypotheses to
adapt to the original Q2/Q8 block formats and measure in LIE.

The pre-port selected **467.560 PP / 14.480 AR TG**
[16K kernel profile](GLM53-CURRENT-PROFILE-20261013.md) puts routed IQ2
(6.382 s), original-Q8 dense I8 (4.431 s), sparse PV (3.943 s), routed Q2_K
(3.707 s), and KDA (3.533 s) at the front of prefill work. Decode is led by
the original-Q8 pipeline: 3.228 s across four reached K shapes, with K4096
alone at 1.781 s; other Q8 vectors add 0.606 s. A prior matched wave-router
screen improved AR TG **13.572→14.465 tok/s (+6.577%)** and selected a
separate decode switch. Prefill in that pair had an unchanged dispatch.
[Decode result](../config/glm53-route-top8-wave-decode-core16k-157-20261013-r1-results.json).

A subsequent matched original-Q2 16K ABBA port of LIE's ordered IQ2
packed-sign vector dot to GLM's reached routed decode improved AR TG
**14.478→15.104 tok/s (+4.322%)**. Its prefill dispatch remains unchanged;
PP 467.800→465.945 tok/s moved less than the control spread. The named
profile selects this decode-only port. This is the latest 16K TG checkpoint,
not a measured 128K curve or a GLM quality qualification.
[Details](GLM53-IQ2-ORDERED-DECODE.md).
For prefill, the saved Q8 reconstruction trace puts the missing per-shape
rocBLAS tuning behind a concrete gate: with the current conversion passes,
its 3.096 s F16 GEMM must improve at least 40.5% merely to offset the
1.255 s full-operator deficit against native Q8. An operator-only solution
scan on the two reached original-Q8 shapes comes before another full-model
window. Kyojin's improvement on EXL3 cannot be credited to these shapes.
The [bounded operator probe](GLM53-Q8-ROCBLAS-SCAN.md) now implements that
scan with LIE's exact GEMM layout and an independent result reviewer;
its `.157` synthetic-operand screen found only **7.49%** combined GEMM gain
on the two reached shapes, versus **40.56%** needed to tie the saved full
operator with conversion costs held fixed. Keep this tuner OFF. Valid
negative rocBLAS solution indices caused the frozen probe to skip its
output-bit comparison; the timing stands, numerical equivalence is untested,
and the tool/reviewer have been corrected without rerunning GPU work.
[Measured screen](../config/glm53-q8-rocblas-scan-157-20261013-r1-results.json).

The next isolated KDA transfer is `LIE_GLM53_KDA_QKV_F16`: retain original
Q4_K Q/K and Q8_0 V weights, using pinned MMQ and Q8_1/BK4 WMMA respectively,
but write Q/K/V as F16 and consume them directly in chunk KDA. This adapts
Kyojin's reduced intermediate traffic without assuming EXL3 numerics or
copying its format. The first 16K screen failed on a wrong Q/K Q8_0 binding
before measuring the candidate; its failure and strong closure are retained.
The corrected original-format route compiles and passes focused CPU fixtures.
Its matched original-model 16K screen measured **467.560→465.783 PP tok/s
(−0.380%)** and **14.480→14.476 AR TG tok/s**. The PP deficit is below
control spread, so it has no demonstrated gain and remains OFF. The AR
decode dispatch is unchanged. Output-ID divergence is recorded separately
from the performance decision. [Screen result](../config/glm53-kda-qkv-f16-core16k-157-20261013-r2-results.json).
The next PP experiment must address a larger measured cost than QKV
intermediate traffic.
[The corrected original-block MoE audit](GLM53-MPW2-ORIGINAL-BLOCK-PORT.md)
shows that Kyojin's wave-private weight ownership and two-bank activation
pipeline are already present in the selected IQ2_XXS/Q2_K prefill path.
Remaining source differences are layout, resource and shape choices, plus
Kyojin's per-shape dense GEMM solution search and different two-pass GLM
sparse QK/PV tile geometry. Its one-shot KV1 path is optional, not its default.
The current selected profile attributes **10.090 s/request** to the routed
families; this is a prioritization signal, not a projected gain.

The subsequent isolated Kyojin activation-LDS XOR port to paired original
IQ2 BM128/BN128 lost **468.093→453.039 PP tok/s (−3.216%)** in a matched
ABBA screen; ordinary AR TG stayed flat. It remains OFF. The selected
wave-private weights and two activation banks remain in place, so the next
IQ2 experiment must target dynamic decoder/scale or weight-transaction cost
rather than assume a static LDS-layout reduction is a speedup.
[XOR screen](GLM53-IQ2-ACT-XOR.md).
An independent [uniform IQ2 tile schedule](GLM53-IQ2-UNIFORM-TILES.md)
adapts Kyojin's block-uniform row-group idea without cloning the WMMA chain:
it zero-fills short buckets and removes their repeated per-stage tail check.
The GPU-masked candidate retains 32 static WMMA and no spills, but raises
VGPR 143→189. Its matched original-weight 16K screen lost
**467.721→414.967 PP tok/s (−11.279%)**, with ordinary AR TG flat. It
stays OFF; the full-tile/zero-padding transfer does not close the routed
IQ2 cost at this geometry. A next candidate must reduce the original IQ2
decode/scale or transaction work without inflating padded WMMA work.

The subsequent arithmetic sign-mask port replaced four original-IQ2 sign
table loads with parity/bit arithmetic only in the selected paired prefill
kernel. The exhaustive 128-code check matched the pinned GGUF table and the
gfx1151 binary changed only that kernel, reducing static global loads 44→40
with unchanged 143 VGPR and no spills. Its original-model 16K ABBA screen
measured **467.032→466.174 PP tok/s (−0.184%)** and unchanged-path AR TG
**15.095→15.098 tok/s**. The PP difference is smaller than the control
spread; it remains OFF. The table-load reduction is therefore not a reason
to project a routed-IQ2 whole-request gain. [Arithmetic-sign result](GLM53-IQ2-ARITH-SIGNS.md).

The BM128/BN128 paired prefill candidate changes row ownership and token width
while retaining the original IQ2/Q2 bytes and decode dispatch. Its matched
original-Q2 16K screen measured **437.208→438.233 PP tok/s (+0.234%)** with
flat AR TG. The named candidate profile now selects it for prefill; its small
effect and longer-context behavior remain to be checked in a composed run.
[Matched result](../config/glm53-iq2-pair-bn128-core16k-157-20261013-r1-results.json).

The separate packed original-Q2_K down BN64 tile measured
**439.420→441.750 PP tok/s (+0.530%)** with IQ2 BN128 held fixed, and flat
AR TG at about 13.573 tok/s. Both candidate PP samples exceeded both controls.
It is selected for wide prefill in the named profile; the pair does not yet
qualify the composed long-context curve.
[Matched Q2 result](../config/glm53-q2-down-bn64-packed-core16k-157-20261013-r1-results.json).

The next matched original-Q2 16K pair selected wave-parallel top-8 only for
batched prefill: **441.780→454.048 PP tok/s (+2.777%)** and 37.086→36.084 s
prefill latency. One-token AR still launches the scalar router; its
13.575→13.553 tok/s timing movement is a guard, not a benefit. All four
128-token outputs were identical. This pair has two samples per arm and does
not establish the 128K curve.
[Matched router result](../config/glm53-route-top8-wave-core16k-157-20261013-r1-results.json).

The following **separate** decode-only switch now selects the same wave
algorithm for direct single-token routing. Its original-Q2 ABBA pair measured
13.572→14.465 AR TG tok/s, with batched prefill unchanged. Thus both phases
now have independently selected implementations; neither gain is inferred
from the other phase's timer.
[Matched decode result](../config/glm53-route-top8-wave-decode-core16k-157-20261013-r1-results.json).

## Targets and current distance

| Phase and context | LIE current reference | Kyojin published reference | Interpretation |
| --- | ---: | ---: | --- |
| PP 8K | matched LIE baseline still to be measured on the current composed binary | 634 tok/s | First short-context curve checkpoint |
| PP 16K | 428.599 tok/s (Oct 11 baseline); retained selected-control milestone 467.560 tok/s; latest matched four-wave PV candidate 481.909 tok/s | no published point | Exact LIE gate: reach 600 tok/s, then compare the Kyojin curve directionally |
| PP 32K | current matched baseline pending | 637 tok/s | Kyojin's published peak; LIE must use identical original-model inputs between arms |
| PP 64K | current matched baseline pending | 613 tok/s | Track index/DSA growth separately from matrix throughput |
| PP 128K | BF16/router composition 388.754 vs its own 317.331 tok/s control; not the latest 16K composition | 589 tok/s | Measure the composed winners here after the isolated 16K screens |
| PP 256K | current matched baseline pending | 567 tok/s | Kyojin supports this point; LIE's HTTP context target is 256K, but benchmark capacity and memory must be verified |
| AR TG 16K | 12.195 tok/s (Oct 11 baseline); latest matched ordered-IQ2 candidate 15.104 tok/s | no comparable plain-AR figure | The decode-only router gained +6.577% in its isolated pair; ordered IQ2 then gained +4.322% against its own 14.478 control. These are separate pairs, not added percentages |
| MTP TG 16K | 6.213 tok/s in the saved opt-in batch-head pair; 128 outputs, 71 rounds, 209 drafted, 57 accepted | approximately 30–32 tok/s | Separate speculative series; the embedded draft/verify/accept/reject path exists, but is slower than independently measured AR and has no long-context qualification |

The 600 tok/s PP milestone on the canonical 16K baseline means reducing
prefill from 38.227 s to 27.307 s: 10.920 s less latency, or 39.99% more
throughput. This is a whole-request target. Kernel durations from instrumented
traces rank work but are not savings that can be subtracted one-for-one.
The latest selected-control 16K rate of 467.560 tok/s corresponds to 35.042 s
of prefill; reaching 600 still requires about **7.735 s** less latency, or
**28.32%** more throughput. This rate comes from the corrected KDA F16 ABBA
screen's unchanged control arm; the candidate is OFF. The fresh kernel-cost
trace uses that exact control binary. A matched long-context curve remains
open. [Current matched result](../config/glm53-kda-qkv-f16-core16k-157-20261013-r2-results.json),
[fresh cost profile](../config/glm53-composed-profile16k-157-20261013-r1-results.json).
After selecting the independently screened four-wave sparse PV variant for
prefill, the latest matched 16K candidate is **481.909 tok/s**, or 33.998 s
for 16,384 tokens. Relative to this new point, the 600 tok/s milestone still
needs about **6.691 s** less prefill time (24.5% more throughput). The older
467.560 point remains the fixed profile reference; do not subtract kernel
times measured there from the new candidate as if it had a fresh profile.
[Four-wave result](../config/glm53-pv-4wave-core16k-157-20261013-r1-results.json).
The 16K trace contains 6.382 s routed IQ2, 4.431 s dense Q8, 3.943 s
sparse PV, 3.707 s routed Q2 and 3.533 s KDA. Even deleting the entire
IQ2 stage would save less than the 7.735 s target. A plausible route to
600 therefore needs sizeable measured savings across several stages; small
static instruction reductions cannot be added as if they were kernel-time
reductions. The recent arithmetic-sign screen reinforces that limit: four
fewer static loads in the selected IQ2 kernel changed whole-request PP by
only −0.184%, within the control spread.
Those five families total 21.996 s in the instrumented request. If every
other cost were fixed, meeting the 7.735 s whole-request gap solely there
would require reducing their *combined time* by at least 35.2% (about 1.54×
combined kernel throughput). Focusing only on IQ2, Q8 and PV would require
52.4% of their 14.756 s total. These are scale checks, not speedup forecasts:
instrumentation and kernel overlap prevent treating the saved durations as
additive end-to-end savings. They explain why the next measurements must
identify a substantial mechanism in more than one reached family.
Kyojin's 8K/32K/64K/128K/256K rates are useful targets, not a controlled
speedup ratio: its model pack, token IDs, warmup and source/binary provenance
differ. There is no published Kyojin 16K point.

### Historical progress and isolated increments

Keep the historical reference visible alongside the newest pair. The following
table uses **per-request medians in both rows**, retaining the established
October 11 baseline rather than changing it to a new statistic.

| Original Q2, 16K / C1 / chunk2048 / TG128 / cache0 / AR | PP tok/s | AR TG tok/s |
| --- | ---: | ---: |
| October 11 reference, binary `4d3f8943…`, four requests | 428.599 | 12.195 |
| Selected PV composition, binary `45ca4fc0…`, two candidate requests | 436.074 | 13.599 |
| Observed change between windows | +1.74% | +11.52% |

The mean decode phase duration for 128 calls falls from **10.496 s to 9.412 s**.
This is measured progress across saved windows, not an attribution of the
entire improvement to the last patch. The same-window PV pair already starts
at 13.595 TG. The subsequent Q8 triple-group pair starts at 13.589 and falls
to 13.552; only that additional toggle stays OFF. Report these two comparison
levels together. [Historical reference](../config/glm53-oct11-profile-core16k-157-20261012-r4-results.json),
[progress ledger](../config/glm53-progress-since-oct11-20261013.json).

## Promotion rule: choose PP and TG independently

Every candidate is measured on one frozen binary pair and reports PP, AR TG,
TTFT and total wall time. The phase the source actually changes determines
where it can be selected:

* A PP win with flat or worse TG is eligible for the prefill dispatch only.
* A TG win with flat or worse PP is eligible for the decode dispatch only.
* If both improve, select it in both phases only after the implementation has
  an explicit phase-aware dispatch and a composed measurement confirms the
  gains. A whole-request percentage is never split into invented kernel gains.
* If the intended phase is unchanged, its timer is a guard and must not be
  described as a causal gain. A tiny movement in that phase does not earn a
  second dispatch by itself.
* Token IDs, quality scores and numerical deltas are recorded as diagnostics;
  they are not a performance veto. Keep request failures, timer validity and
  GPU resource faults distinct from quality evaluation.

The recent PV LDS-double screen is a useful example. Four original-model
16K C1 requests completed, two per arm, with the sole build delta
`LIE_GLM53_PV_LDS_DOUBLE=OFF→ON`. A local independent review of the collected
raw JSONL reports **430.700→436.074 PP tok/s (+1.248%)** and
**13.5947→13.5990 AR TG tok/s (+0.031%)**. The workload commands exited 0,
but the frozen remote reviewer could not find its repository-relative build
receipt after staging (exit 1). The unchanged frozen reviewer was subsequently
replayed locally with that exact pinned receipt: exit 0, all 46 collected
artifact hashes verified, no repeated inference. The original failure is
preserved. The explicit Kyojin candidate profile now selects **PP only**:
the launcher requires more than 16 tokens and is reached from batched prefill,
not one-token AR decode. No useful TG increment is attributed to PV.
[Recovered review receipt](../evidence/glm53-pv-lds-double-core16k-157-20261012-r2/frozen-review-replay/receipt.json),
[complete result](../config/glm53-pv-lds-double-core16k-157-20261012-r2-results.json).

## Port map: preserve Q2 semantics, transfer the algorithm

| Kyojin mechanism | LIE/Q2 adaptation | Phase and current evidence | Next isolated work |
| --- | --- | --- | --- |
| `mpw2` / `mpw2x`: keep one wave's weight fragments across token rows and reuse activation fragments across output-row groups | Keep antirez IQ2_XXS/Q2_K readers, scales, codebooks and routed metadata. The selected IQ2 BN128 and Q2 BN64 kernels already reuse a decoded output row's weights across eight and four token tiles respectively; distinct output rows cannot share their weights. A four-wave Q2 BN64 candidate instead gives each wave two output-row groups and reuses its activation fragment between them | PP P1. Current selected profile spends 6.382 s in routed IQ2 gate/up and 3.707 s in Q2 down. Depth-two prefetch lost −0.469% on BM256/BN64 and −1.171% on BM128/BN128; activation-fragment V1/V2 lost −1.033%/−0.735%. Four-wave Q2 raised VGPR 97→161 and introduced 48 private bytes/thread; matched original-model PP fell **455.057→449.191 tok/s (−1.289%)**. XOR activation LDS lost **468.093→453.039 PP (−3.216%)**; uniform token tiles lost **467.721→414.967 PP (−11.279%)**. Arithmetic parity/sign masks removed four static loads but measured **467.032→466.174 PP (−0.184%)** | Keep depth-two, four-wave, XOR, uniform-tile and arithmetic-sign options OFF at 16K. Further IQ2 work needs a measured reduction in decoder/scale instructions or weight traffic, not a layout-only or static-load-count change. A new Q2 down port must avoid scratch. Revisit 128K only after an isolated 16K gain |
| Per-shape GEMM tuning and winner selection | Retain LIE's original quantized loaders and W8A8/I8 or WMMA operands. Tune exact M/N/K and row groups; include pack, scale and scratch costs | PP P1 dense Q8/I8 costs 4.431 s and its Q8_1 pack 0.551 s in the earlier selected-profile trace. [Shape attribution](../config/glm53-q8-shape-attribution-20261013.json): BK4/M8192 1.181 s, BK4/M4096 1.113 s, BK2/M4096 0.916 s. BK4 BN64 measured 455.211→452.356 PP (−0.627%); K16384/M4096 F16 WMMA measured 455.254→449.121 PP (−1.347%). WM2/WN4 raised VGPR/LDS loads; earlier BM256 spilled. A new [sixteen-wave 128x128 BK4 adaptation](GLM53-Q8-BK4-WAVE16.md) compiles locally with 203→162 VGPR/thread and no spills but has no model timing yet | Keep BN64 and wide F16 OFF at 16K. Screen the sixteen-wave BK4 tile on the original model after Q2 releases `.157`; account for 512-thread residency and full pack/request time. The two BK4 shapes cost 2.293 s in the older trace; reprofile the new selected PV binary before attributing current cost |
| Q8 GEMV load/compute pipeline | Preserve GGUF Q8_0 weights and Q8_1 activation scales. Reuse the already connected independent block groups; transfer Kyojin's overlap schedule, not EXL3's int8 residual formula | AR TG P1: the current selected-profile trace puts the four Q8 pipeline shapes plus other Q8 vectors at 3.834 s, 45.9% of its 8.352 s decode kernel sum; K4096 alone costs 1.781 s. Triple-group K4096 measured 13.589→13.552 TG (−0.272%). A two-row K4096 variant shares input loads and reduces static global loads by 25% per two rows, yet matched TG fell 14.479→14.361 (−0.811%) | Preserve the two-group, one-row route. Profile dynamic memory and occupancy before another grouped-row trial; fewer static loads alone are insufficient. Keep both negative decode variants OFF |
| Shape-specialized output tiles and split reductions | Adapt Kyojin's row grouping to LIE's actual IQ2/Q2 block stride, row tails and expert assignment map; include reduction/merge traffic | PP for expert GEMMs; TG for one-row expert vectors. Existing Q2-down BM256 showed context-dependent signs (−3.19% at 16K, +1.06% at 128K in one-shot screens). Packed original-Q2_K BN64 measured +0.530% whole-request PP against BN48 in a matched 16K pair. F16 Q2 output and matching combine then measured +1.291% PP on the composed 460 tok/s parent, with decode unchanged | Keep BN64 and F16 output on prefill only in the explicit performance profile. The F16 boundary has a real historical GLM logit difference and requires a separate quality review before release-default use. Check 128K before long-context selection; keep decode on its independent path |
| Fused/split attention with online softmax | Preserve DSA selected-key semantics and query/key indexing. Reuse Q/K tiles and PV fragments where their lifetime permits; count partial-output merge and LDS use | PP P1 current selected-profile sparse DSA PV costs 3.943 s and QK 2.204 s. PV LDS-double is selected for PP only (+1.248%); paired-head DSA previously measured +1.07% AR TG in a separate screen | Prioritize 128K DSA index/score/PV profiling, then independently test query/key reuse, PV tile shape and split-key merge. Count full attention traffic, including reductions; keep decode selection separate |
| GPU greedy selection and reduced host readback | Keep logits on device for argmax and only transfer the selected token/diagnostics. Preserve tie behavior and non-finite reporting | AR TG low priority: saved argmax gain was only +0.029%; MTP host readback can matter more because each verification has wider logits | Fold into a larger decode composition after Q8/DSA work. For MTP separately time device verify, accepted burst, correction/replay and host synchronization |
| GPU expert top-k routing | Adapt Kyojin's GPU-parallel corrected top-k to the original GLM sigmoid/bias/top-8 contract, with one wave per token and lower-ID ties | PP wave route measured 441.780→454.048 tok/s (+2.777%); a separate one-token AR route measured 13.572→14.465 TG tok/s (+6.577%) | Keep the two independently selected phase dispatches. The profiled prefill router costs 0.00857 s for 336 calls; focus on larger kernels and check 128K composition |
| MTP speculative verification | Implement draft-state and target-state advancement, accepted-prefix commit, mismatch correction and replay using GLM's embedded predictor | MTP TG only. The approximately 30–32 tok/s Kyojin figure is not comparable to LIE's 12.2 tok/s one-token AR | Complete state/partial-accept contracts first, then measure acceptance length and full end-to-end tokens/s at the same output length. Keep AR fallback and report both accepted tokens/s and generated tokens/s |
| KDA, mHC, routing and residual fusion | Move only the producer/consumer boundary that saves a materialized pass; retain each original Q2/Q8/BF16 format and update order | Current selected-profile PP KDA costs 3.533 s; mHC/normalization 2.994 s. Earlier KDA block-16 gained +4.27% PP at 16K and +10.28% at 128K in separate one-sample screens. Decode mHC fusion gained +4.65%/+4.69% TG at 2K/16K with flat PP | Keep decode mHC decode-only and prefill apply→mix prefill-only. Compare against the current composed parent; do not add historical percentages |

This distinction matters because register width is not the quantization cost.
Q2 and Q8 values can both occupy 32-bit registers after unpacking, while the
instruction count, block-scale work, memory transaction shape, tile reuse and
register pressure differ. We transfer the schedule and data reuse only after
mapping them onto the original Q2/Q8 representation. A representation
mismatch is a porting task, not a reason to discard a useful algorithm.

## Execution sequence and gates

### 1. Lock the reference and close the measurement loop

Keep the canonical 16K contract fixed: original physical IDs, C1, AR/no MTP,
chunk 2048, TG128, cache off, same host/model/build state. Continue from the
October 11 baseline and report a separate build ID for each composed parent.
For each small screen use control/candidate/candidate/control, preserve both
raw event streams and actual process exits, and independently review the
artifact hashes. Fix the reviewer staging bug before the next full model
screen; do not re-run a workload just to repair its local evidence path.

### 2. PP wave: prioritize large current costs and genuine Kyojin transfers

1. **Done:** retain PV LDS-double for PP only after recovery of the frozen
   reviewer. Its isolated +1.25% PP increment is included in the explicit
   candidate profile; decode stays on its prior route.
2. **In progress:** original-IQ2 `mpw2x` adaptation. Keep the already-measured
   scale-reuse contributor (+0.710% PP on its own pair). The depth-two raw
   weight ring stays OFF after its negative screen. Activation-fragment V1
   measured **437.235→432.720 PP tok/s (−1.033%)**. A V2 guarded chain
   reduced static WMMA 56→32 and VGPR 203→163, with unchanged LDS and no
   spills, yet its own original-Q2 ABBA comparison measured
   **437.029→433.816 PP tok/s (−0.735%)**. Decode dispatch remained flat in
   both screens. Both activation schedules stay OFF. The separate BM128/BN128
   original-IQ2 row/token geometry then measured **437.208→438.233 PP tok/s
   (+0.234%)** on its own ABBA pair and is selected for wide prefill in the
   named profile. The negative depth-two raw-weight result was for BM256/BN64,
   so it does not measure the selected BM128/BN128 tile. A separate opt-in
   BN128 ring now has a GPU-masked Release build: only the paired-IQ2
   BM128/BN128 device symbol changes, with 143→147 VGPR, zero spills and
   unchanged 32 static WMMA instructions. Its [ISA audit](../config/glm53-iq2-prefetch-bn128-load-isa-20261013-r1.json)
   finds global rather than flat loads in both arms, so Kyojin's explicit
   global-address-space trick is already realized in this compiled path.
   The [original-Q2 16K ABBA result](../config/glm53-iq2-prefetch-bn128-core16k-157-20261013-r2-results.json)
   is **454.401→449.079 PP tok/s (−1.171%)** with TG effectively flat;
   both candidate PP samples lost. The BM128 ring therefore stays OFF at 16K.
   The selected IQ2 BN128 already reuses each decoded row across eight token
   tiles. A CTA-local code/sign table port then changed only that paired
   original-IQ2 kernel, with 44→38 static global loads and no spills, but
   whole-model 16K PP fell **455.252→444.084 tok/s (−2.453%)**. It remains
   OFF. The table strategy is not a demonstrated memory bottleneck on this
   selected shape. Move to decoder work or activation delivery on reached original
   IQ2/Q2 shapes, and prioritize dense Q8/I8 and Q2-down costs before another
   prefetch-depth variant. A separate 128K result would be needed to decide
   that context.
   One remaining pinned Kyojin `mpw2x` experiment specializes the *live*
   expert-row-group count (6/7/8) outside its K loop. A LIE port would
   specialize `live_tok_tiles` while still skipping inactive WMMA; this is
   different from the rejected zero-padded uniform tile, which executed
   extra WMMA. At a 2K chunk, top-8 routing provides 16,384 assignments to
   288 experts, or 56.9 rows/expert on average, but the saved trace lacks an
   expert occupancy histogram. Measure the actual 6/7/8-tile frequency
   before compiling duplicate K-loop bodies or predicting a gain. Kyojin
   keeps `mpw2x` opt-in, so its published rate is not evidence for this
   particular specialization.
   A [GPU-masked local prototype](GLM53-IQ2-LIVE-TILES.md) confirmed the
   compile-time 6/7/8 split is possible with original IQ2_XXS weights, but
   its generic lambda changed four other routed device bodies. The isolated
   opt-in build now resolves that attribution problem: all 17 existing routed
   bodies are byte-identical in the paired builds and one selected IQ2 body
   is added. Its 143→256 VGPR/thread increase remains a serious occupancy
   risk. A default-OFF histogram diagnostic now builds with unchanged routed
   device bodies. The admitted original-model histogram measured 33,063 of
   94,450 routed tasks (35.006%) in the 6/7/8 cases; its synchronization
   makes its timing invalid as a speed sample. The 2K/top-8/288-expert mean
   of 56.9 assignments per expert had hidden this skew. The isolated 6/7/8
   candidate then lost **483.915→460.182 PP tok/s (−4.904%)** in the
   original-model 16K ABBA, with unchanged AR dispatch. Keep it OFF.
   The 256-VGPR body is a plausible cost, not a diagnosed cause. A local
   eight-only object lowers this to 191 VGPR/thread and 23,188 body bytes;
   it still exceeds the selected 143 VGPR/thread and is unmeasured. Connect
   this narrower form as an isolated opt-in build before deciding whether
   it earns a matched full-model window. Return to original-IQ2 decoder/scale
   and activation traffic if the request still loses.
   [Diagnostic, static screen, performance and limits](GLM53-IQ2-LIVE-TILES.md).
3. **Promoted in the explicit prefill composition:** fuse the prefill KDA `finish` normalization into the
   next original-Q8 projection's Q8_1 activation packing. The source keeps
   Kyojin's selected chunk KDA core and original Q8_0 weights; C17 chooses
   only the KDA prefill branch. Two GPU-masked gfx1151 builds and focused
   batch-graph/dense-layout tests pass, with byte-identical KDA and Q8 HIP
   objects. The original-weight physical-16K ABBA comparison measured
   **454.815→460.156 PP tok/s (+1.174%)** and **14.452→14.470 TG tok/s**;
   decode dispatch is unchanged, so no TG gain is attributed to this port.
   Keep the option prefill-only and verify it on longer contexts before
   treating it as a curve-wide improvement. The observed gain is far below
   the 1.156 s `finish` profile cost because the fused kernel still performs
   normalization and packing.
   [Local receipt](../config/glm53-kda-pack-output-codegen-20261013-r1.json),
   [matched result](../config/glm53-kda-pack-output-core16k-157-20261013-r1-results.json).
4. **Measured larger Kyojin transfer:** its `LinearEXL3.reconstruct_hgemm` uses
   temporarily reconstructed F16 weights for sufficiently wide prefill, a
   library GEMM, and an F16 output followed by F32 widening when required.
   Its ROCm path also selects a per-shape rocBLAS solution. Adapt this schedule
   to the *original Q8_0* blocks only for the reached K4096/M8192 and
   K8192/M4096, N>=1024 prefill shapes; leave decode and all other matrices
   untouched. At N2048, F16 weights+input+output require 112.25 MiB with
   Kyojin's K+64 F16 input pitch, within the existing 256 MiB `GB_EXPERT`
   extent; the new C17 plan and GPU wrapper
   check that lifetime/alias boundary. Compare
   reconstruction, input conversion, GEMM, output widening and whole-request
   PP separately against the selected W8A8 path. These two GEMM kernels
   currently total 2.293 s/request; activation packing is accounted for
   separately and cannot be assigned wholly to these shapes. Begin with the
   installed hipBLAS/rocBLAS baseline, then profile the four stages before
   spending a separate window on tuning or cache. No model conversion or
   persistent cache was required for the first screen.
   The exact-shape Q8_0 implementation passed graph/layout/sanitizer checks.
   Its original-model 16K ABBA screen measured **452.568→436.578 PP tok/s
   (−3.533%)** with decode flat; keep the option OFF. This first screen uses
   default HIPBLAS. Two candidate traces attribute **3.096 s** to the
   library GEMM and only **0.247 s** to unpack, **0.209 s** to input
   conversion, and **0.138 s** to output widening. The diagnostic dense
   path is about **1.255 s** slower than the separate selected-control
   trace, agreeing in sign and scale with the matched unprofiled ABBA loss.
   Kyojin's per-shape rocBLAS solution search has now been screened on the
   two reached original-Q8 shapes, but its
   cited 20–35% gains for EXL3 shapes would save only 0.619–1.083 s if
   they transferred directly to this 3.096 s GEMM; do not assume they do.
   The diagnostic 1.255 s dense-path deficit would require a **40.5%**
   improvement in that GEMM for tuning alone to break even with selected
   W8A8. Even a hypothetical 35% library win plus the measured upper bound
   of 0.102 s saved by a 2 GiB stable reconstruction cache still leaves
   about 0.07 s of the deficit. The measured 7.49% GEMM-only rocBLAS solution
   gain also misses the 40.56% gate. Do not spend a full original-model ABBA
   window on this measured solution. A fundamentally different Q8 reuse or
   fusion mechanism remains open, after the larger routed IQ2 and DSA costs.
   Kyojin's EXL3 representation and rates are not a prediction for Q8_0.
   Kyojin also has an opt-in prefill reconstruction cache (`hadP`, default
   OFF), keyed by weight identity across outer chunks. The selected LIE trace
   has 272 calls per reached BK4 shape over eight 2K chunks. The independent
   model metadata identifies 34 trunk KDA layers, matching 34 matrices per
   shape and 68 original-Q8 matrices in all. Their reconstructed F16 weights
   would occupy 4.25 GiB; a 2 GiB budget can retain at most 32. A plain LRU
   would evict entries before the next chunk, so any LIE adaptation needs a
   C17-owned stable admission policy and explicit hit/miss evidence. Even
   a perfect 2 GiB stable admission of 32/68 equal-size matrices across
   the seven later chunks could save at most **0.102 s** of the observed
   0.247 s unpack cost; retaining all 4.25 GiB would save at most
   **0.216 s** after the first chunk. Cache alone cannot recover the
   1.255 s diagnostic dense-path gap, so defer it until GEMM is competitive.
   It cannot improve the existing I8 path by itself.
   [Current padded build receipt](../config/glm53-q8-recon-hgemm-codegen-20261013-r2.json),
   [matched 16K result](../config/glm53-q8-recon-hgemm-core16k-157-20261013-r2-results.json),
   [candidate stage profile](../config/glm53-q8-recon-stage-profile16k-157-20261013-r1-results.json),
   [Pinned Kyojin source](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/quant/exl3.py),
   [ROCm GEMM implementation](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/hgemm.cu).
5. Re-profile DSA index and sparse PV at 128K. Kyojin's default GLM sparse
   prefill already uses two-pass QK/statistics and PV with stored F32 scores,
   as does the current LIE port. A one-shot online-softmax rewrite is not an
   unported default Kyojin gain; test only a specific tile, key-load, or
   split-output difference with a bounded register/LDS cost. Index scores and sparse selected
   keys grow differently from dense matrix work; carry the winning shape only
   across contexts where it remains faster.
   Kyojin also trims QK to the last visible selected-key tile. A local port
   compiled, but a full dispatch audit showed **zero useful tile reduction**
   on the canonical `--chunk 2048` route: LIE's sparse WMMA path is ineligible
   for the first chunk (`position+tokens == 2048`), and later chunks have
   2,051 selected slots, filling all 33 64-key tiles. The no-op option was
   removed before any GPU window. This does not reject a different sparse
   tile or indexer optimization that changes work actually executed.
   The [probability-sharing screen](GLM53-PV-PRECOMPUTE.md) adapted
   Kyojin's stored-score two-pass policy to LIE's two-output-split PV:
   computing F16 probabilities once in a separate global pass reduced
   **468.043→461.031 PP tok/s (−1.498%)** with flat AR TG. It stays OFF;
   a future PV attempt needs a cheaper producer/consumer boundary rather
   than another full-score materialization.
   The opt-in LIE `PV_OSPLIT2` transfer now splits the 512-wide latent PV
   output between two CTAs while keeping the saved score/statistics pass and
   selected-key order. The matched gfx1151 static audit reduces sparse-PV
   VGPR **137→93** and LDS **55,296→30,720 bytes** with no spill; it doubles
   probability staging. The original-Q2 16K ABBA screen measured
   **466.594→467.431 PP tok/s (+0.179%)** with flat AR TG, a signal below
   the 3.89 tok/s control spread. Retain it provisionally in the explicit
   prefill profile, then qualify its contribution in the next composed
   comparison and determine whether its behavior changes at 128K.
   A further [four-wave PV adaptation](GLM53-PV-4WAVE.md) keeps 64-head
   value reuse but uses four 128-column output CTAs and four waves each.
   The GPU-masked original-format build has no spills and reduces LDS
   30,720→18,432 bytes/CTA while increasing VGPR 93→151. Its matched
   original-Q2 16K ABBA measured **468.030→481.909 PP tok/s (+2.965%)**,
   with both candidate samples above both controls and AR TG flat. The
   explicit prefill profile now selects this variant instead of OSPLIT2;
   long-context behavior and the composed curve remain to be measured.
6. **Measured Q2 transfer:** the original-Q2 down half-output/ordered-combine
   boundary cuts logical producer/consumer traffic at each full 2K chunk from
   256 to 128 MiB and raised matched 16K PP **459.889→465.825 tok/s
   (+1.291%)**, with AR TG flat. Select it only for the explicit prefill
   performance profile; retain the real historical F16 numerical divergence
   for the later quality review. Continue adapting useful work in Q2 down,
   original Q4_K and lower-cost KDA/mHC/routing passes. Consolidate only
   after each isolated change has a positive target-phase result.

The next high-cost comparison is routed IQ2 and dense Q8, not another host
callback or launch-only fusion: the current selected 16K trace has about 0.207 s
outside the GPU busy union, while those two kernel families cost 6.382 s and
4.431 s.
Kyojin already groups gate and up and uses a device-built expert tile list;
LIE's paired original-IQ2 kernel and device-built compact list already cover
those two scheduling ideas. Kyojin additionally gathers each token into
expert-sorted F16 rows; LIE's selected path keeps one narrowed token row and
loads it through the compact index. This layout was ported as an opt-in and
later measured **467.230→458.919 PP tok/s** at 16K, so it remains OFF; the
matched result is recorded below. Rechecking the buffer lifetimes had shown a
cheaper memory plan than a new allocation: a padded 2K/top-8/4096 F16 gather
needs at most **161.75 MiB**, while the existing `GB_EXPERT` output reservation
is **256 MiB** and is not consumed until Q2 down finishes. At 1K the figures
are 97.75 MiB and 128 MiB. A prefill-only gather can borrow that output
reservation, then let Q2 down overwrite it after IQ2 gate/up completes.
This still adds a full gather/write and one launch per layer, which the
later full-request screen includes; it needs no persistent GPU allocation.
A smaller boundary experiment
keeps this gather unchanged and stores paired IQ2 SwiGLU output as F16 only
when prefill has more than 16 tokens. It cuts the logical middle write/read
from 128 to 64 MiB for a 2K/top-8/2048 chunk; the row scaler widens on
consumption and one-token decode stays F32. The matched original-model 16K
ABBA result is **466.571→466.420 PP tok/s (−0.032%)**, with unchanged decode
source and **14.485→14.479 AR TG tok/s**. There is no demonstrated gain, so
the option stays OFF. Both arms reproduced their own 128 generated IDs; all
128 differed across arms starting at token zero. This is a numerical
diagnostic, not a performance veto. The physical memory-traffic and occupancy
question remains; the expert-sorted gather cannot be inferred to win from
this boundary screen. [Matched result](../config/glm53-iq2-half-mid-core16k-157-20261013-r1-results.json).
The flat PP result after halving that intermediate makes an output-only
bandwidth fix a weak next bet. A second Kyojin source adaptation separated
gate/up IQ2 GEMMs and F32 SwiGLU for wide prefill buckets, while retaining
the original Q2/Q8 bytes and paired one-token decode. The nonpaired kernel's
static register count fell **255→130 VGPR** with no spill; its LDS allocation
rose **25,728→42,240 bytes**. The original-model matched 16K ABBA measured
**467.346→414.407 PP tok/s (−11.328%)** and **14.482→14.480 AR TG tok/s**.
All four 128-token outputs matched. The two projection passes cost more than
the register reduction saved, so the option stays OFF and the same two-launch
algorithm needs no repeat at 16K. [Split result](../config/glm53-iq2-split-core16k-157-20261013-r1-results.json).
A following single-GEMM candidate placed matching gate/up rows in one wave's
epilogue. The selected BN128 kernel's static `s_barrier` count fell **18→2**,
without spill and with unchanged 42,240-byte LDS allocation. Its matched
original-Q2 16K ABBA measured **466.648→465.672 PP tok/s (−0.209%)** and
**14.487→14.482 AR TG tok/s**. All four output-ID sequences matched.
The control-arm spread exceeds the PP difference, so this screen establishes
no whole-request gain and the option stays OFF. It also shows that eliminating
those epilogue barriers alone will not close the 600 tok/s gap.
[Wave-local result](../config/glm53-iq2-pair-wave-core16k-157-20261013-r1-results.json).

The next Kyojin data-layout transfer sorted original-IQ2 F16 activations by
expert rank in the existing `GB_EXPERT` output allocation. The paired BN128
kernel then indexed that contiguous input directly; one-token decode kept
the selected token-major path. Static gfx1151 global-load instructions in
the paired kernel fell **44→40**, with the same 143 VGPR, 42,240-byte LDS
allocation and no spill. In the full-request original-Q2 16K ABBA screen,
however, PP fell **467.230→458.919 tok/s (−1.779%)** while AR TG stayed
**14.479→14.485 tok/s**. The two candidate PP samples, 459.326 and 458.514,
were below both controls, 468.409 and 466.057. All four 128-token output-ID
sequences matched. The gather/write and launch cost outweigh the saved
indirect loads at this geometry, so the option remains OFF; another standalone
copy of this gather at 16K has no basis. A future sorted-input attempt needs
to **fuse preparation with an already required operation** or demonstrate
enough reuse across more than one projection to pay for the copy. The current
whole-request result cannot identify the exact gather cost on its own.
[Sorted-input result](../config/glm53-iq2-sorted-input-core16k-157-20261013-r1-results.json).

The selected original-Q8 dense BK4 dispatch was also checked directly
against BK2 on its two reached wide-prefill shapes. BK2 reduced static
resources from 203 to 180 VGPR and from 36,864 to 18,432 LDS bytes per CTA,
but matched whole-request PP was **467.113→467.164 tok/s (+0.011%)**, below
the 2.57 tok/s spread between the two BK4 controls. AR TG was
**14.484→14.482 tok/s** and all four 128-token outputs matched. This is
no measurable win for changing the existing dispatch; BK4 remains selected.
The next Q8 change must alter weight/scale traffic, activation reuse or useful
WMMA work rather than merely switch BK4/BK2 or shrink the token tile.
[Q8 dispatch result](../config/glm53-q8-bk4-recheck-core16k-157-20261013-r1-results.json).

A [BN256 sixteen-wave original-Q8 tile](GLM53-Q8-BN256-WAVE16.md) compiles
as an independent opt-in full bench build for both reached BK4 output types.
At N=2,048 it halves the logical repeated weight reads relative to BN128 by
halving the CTA count. Relative to the selected eight-wave control it changes
36,864→55,296 LDS bytes and 203→196 VGPR per thread, without reported spills.
The two local binaries have pinned hashes and twelve identical common dense
device-function bodies; a partial 256-token tail uses the selected BN128 tile.
Its original-model physical-16K ABBA screen measured **483.050→472.015 PP
tok/s (−2.284%)** with unchanged-path AR TG **14.934→14.926 tok/s**. All four
requests and independent review passed. Keep BN256 OFF; extra LDS and
512-thread residency remain hypotheses for the loss, not proven causes.
Actual DRAM reuse and GPU residency were not profiled. The separate BN128
sixteen-wave candidate is still unmeasured. The Gufo kernel-optimization
skill's instruction to compare complete production traffic, not just logical
weight reuse, explains why halved CTA count was not a promotion criterion.
[Measured result](../config/glm53-q8-bn256-wave16-core16k-157-20261013-r1-results.json).

The next diagnostic should use the same original 16K input and the saved
467.560-PP binary, filtering the reached paired-IQ2 kernel before collecting
counters. The installed gfx1151 catalog exposes `SQ_INSTS_VALU`,
`SQ_INSTS_LDS`, `SQ_INSTS_TEX_LOAD`, `SQ_WAVE_CYCLES`, `SQ_BUSY_CYCLES` and
`SQ_WAVES_sum`; it does **not** list `SQ_INSTS_VMEM_RD` or the proposed
`TCC_EA_RDREQ` counters. Do not submit unsupported names. Calibrate each
non-wave counter against a known instruction/load fixture in an admitted
window before using it to infer a decoder-versus-memory bottleneck. A
same-repository gfx1151 control already found that `SQ_WAVES_sum`
matched its known fixture, while derived `FETCH_SIZE` reported exactly half
the known 256 MiB payload in 10/10 runs; that bandwidth metric is
**unqualified** and must not be corrected by an assumed factor of two.
Each instruction or memory counter needs its own declared control before it
is used to attribute this GLM kernel. Counter collection is for bottleneck
attribution; use the
normal unprofiled core run for PP/TG.
[Counter calibration](../config/q2-counter-calibration-results.json).
The [arithmetic-sign candidate](GLM53-IQ2-ARITH-SIGNS.md) ported Kyojin's
arithmetic-decoder idea to original IQ2 parity masks. Its selected kernel
has 44→40 static global loads and no register/spill change, at the cost of
eight more integer multiplies and four bit-count instructions. The completed
original-model 16K ABBA measured 467.032→466.174 PP tok/s, within control
spread; the option stays OFF. This strengthens the need for the
[counter calibration](GLM53-COUNTER-CALIBRATION.md) before another blind
static-load or instruction-count change.
If the IQ2 path spends most work in decoder instructions, port a codebook/scale
schedule that retains the original IQ2 bytes. If memory transactions dominate,
investigate reuse within the paired kernel or a fused gather/route operation;
the separately launched sorted gather has already lost in the full request.
The same diagnostic should cover
the reached Q8 BK4 dense shapes and one-token Q8 decode separately.
Fusing the current expert combiner with the following mHC expansion would remove one 32 MiB F32
intermediate write and read per full chunk/layer, but it would preserve the
eight expert reads and the mHC residual traffic; it is a lower-priority
candidate until the 6.382 s IQ2 path is reduced.

### 3. AR TG wave: target repeated per-token costs

1. **Screen completed:** Q8 K4096 triple-group lookahead gives −0.272% TG
   in four ABBA requests; both candidates are below both controls, so this
   exact toggle stays OFF. Preserve the existing two-group winner. Analyze
   Q8 activation/weight reuse and reached K8192/K16384 schedules separately;
   the negative K4096 result does not exclude different shape adaptations.
   A separate K8192/K16384 three-group candidate passed local Release
   build and static audit (25 versus 19 VGPR, zero spills), then measured
   **13.57525→13.56547 AR TG tok/s (−0.0721%)** in a matched model pair.
   This exact variant also stays OFF. A further Q8 attempt needs a different
   data-reuse or load-placement mechanism, not another group-count toggle.
2. The current selected profile already composes decode-only mHC fusion and
   paired-head DSA. Keep their dispatch selected; remeasure only when another
   decode change is composed with them on the same parent.
3. Profile IQ2 vector, expert routing and DSA attention by tensor role. Reduce
   repeated block-scale/address work and activation delivery before expanding
   tiles; measure the full AR request to catch synchronization or merge costs.
4. Keep greedy selection/readback fusion as a low-cost composition item, not
   the primary route to Kyojin's MTP throughput.

### 4. MTP as a separate decode milestone

The embedded predictor, target verification and accepted-prefix state
transactions are already connected. The saved original-Q2 16K batch-head
pair reached only 6.213 tok/s with 1.803 output tokens per round. At its
observed 290 ms/round, even four tokens per round cannot reach 30 tok/s.
Use the new opt-in [per-burst trace](GLM53-MTP-BURST-TRACE.md) to rank
predictor, target verification, commit and correction costs on the original
model before adding Kyojin's cost gate, confidence-truncated drafting or
fused catch-up. Measure the same generated-token count as AR and keep the MTP
series separate from plain decode. The trace is diagnostic and must be OFF
for the matched PP/TG comparison.

### 5. Compose and measure the full curve

After isolated winners are identified, compose PP-selected and TG-selected
choices independently. Do not multiply or sum their single-candidate
percentages. First confirm the 16K target with a repeated same-window
comparison; then fill 2K, 8K, 32K, 64K, 128K and 256K with the same token
contract per context. Report the full per-context PP, AR TG, TTFT and wall
time, and a separate MTP series. A change is retained in the phase where it
reproducibly improves the full request, even if the other phase is flat or
slower. Final quality evaluation is a separate diagnostic after the performance
composition; it does not retroactively erase measured speedups.

## What counts as progress

The project is not at the target yet: the latest independently measured
four-wave PV prefill candidate reaches **481.909 PP tok/s** at 16K. Reaching
600 still requires **24.5%** more throughput or about **6.691 s** less
16K prefill latency. The earlier 467.560 selected-control trace still ranks
kernel families, but does not profile the later four-wave composition.
No matched current LIE 8K/32K/64K/256K curve or plain-AR Kyojin reference
exists. The latest matched ordered-IQ2 AR candidate reaches **15.104 tok/s**;
the earlier **14.480 tok/s** figure belongs to an older composition. Small
gains matter because the PP hot path has several
multi-second families and the TG path repeats its dominant work for every
generated token. The current evidence points to separate PP and TG policies,
not a single universal kernel configuration. Each newly measured positive
phase increment remains a candidate for that phase and can be composed after
its cost and interaction are understood.
