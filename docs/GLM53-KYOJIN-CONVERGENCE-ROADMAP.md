<!-- SPDX-License-Identifier: MIT -->
# Roadmap to Kyojin-class GLM-5.3-Flash throughput

This roadmap translates Kyojin's measured GLM rates and source techniques to
LIE's **original antirez Q2 GGUF**. It treats prefill (PP), one-token
autoregressive decode (AR TG), and speculative MTP decode as separate targets.
Kyojin's EXL3 unpacking, tensor layout, expert quantization and measured
throughput are not assumed to transfer unchanged. Its scheduling, tiling,
weight reuse, shape selection and speculative execution are hypotheses to
adapt to the original Q2/Q8 block formats and measure in LIE.

## Targets and current distance

| Phase and context | LIE current reference | Kyojin published reference | Interpretation |
| --- | ---: | ---: | --- |
| PP 8K | matched LIE baseline still to be measured on the current composed binary | 634 tok/s | First short-context curve checkpoint |
| PP 16K | 428.599 tok/s (Oct 11 canonical baseline); latest separate composed screen control 430.700 | no published point | Exact LIE gate: reach 600 tok/s, then compare the Kyojin curve directionally |
| PP 32K | current matched baseline pending | 637 tok/s | Kyojin's published peak; LIE must use identical original-model inputs between arms |
| PP 64K | current matched baseline pending | 613 tok/s | Track index/DSA growth separately from matrix throughput |
| PP 128K | prior composed LIE point 330.537 tok/s; not the Oct 11 binary | 589 tok/s | Rebuild a matched baseline before claiming distance |
| PP 256K | current matched baseline pending | 567 tok/s | Kyojin supports this point; LIE's HTTP context target is 256K, but benchmark capacity and memory must be verified |
| AR TG 16K | 12.195 tok/s (Oct 11 baseline); 13.595–13.599 on the latest composed screen | no comparable plain-AR figure | Improve one-token decode without counting MTP work |
| MTP TG | not qualified for GLM | approximately 30–32 tok/s | Separate target: needs a correct draft/verify/accept/reject path and accepted-token accounting |

The 600 tok/s PP milestone on the canonical 16K baseline means reducing
prefill from 38.227 s to 27.307 s: 10.920 s less latency, or 39.99% more
throughput. This is a whole-request target. Kernel durations from instrumented
traces rank work but are not savings that can be subtracted one-for-one.
Kyojin's 8K/32K/64K/128K/256K rates are useful targets, not a controlled
speedup ratio: its model pack, token IDs, warmup and source/binary provenance
differ. There is no published Kyojin 16K point.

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
receipt after staging, so this remains a diagnostic screen rather than a
qualified promotion. The data supports a **PP-only** candidate; it does not
show a useful TG gain. The review-path failure and independent reconstruction
are retained in [screen evidence](../evidence/glm53-pv-lds-double-core16k-157-20261012-r2/local-independent-review.json).

## Port map: preserve Q2 semantics, transfer the algorithm

| Kyojin mechanism | LIE/Q2 adaptation | Phase and current evidence | Next isolated work |
| --- | --- | --- | --- |
| `mpw2` / `mpw2x`: reuse decoded weights and activations over multiple expert output tiles; overlap next K-slice loads | Keep antirez IQ2_XXS/Q2_K readers, scales, codebooks and routed metadata. Reorganize ownership so one loaded original-format block feeds several output rows; do not substitute EXL3 unpack code or convert weights | PP P1. Current routed IQ2 gate/up costs 6.949 s and Q2 down 4.143 s in the saved 16K stage trace; compact IQ2 depth-two raw-weight prefetch measured −0.469% PP and +0.023% TG on its own pair, so that exact depth-two toggle stays off | Test scale reuse alone against the exact current original-IQ2 parent; then a two-slot register ring for raw packed blocks; then LDS activation staging as a separate candidate. Check generated waits, VGPR allocation, occupancy and spills before device runs |
| Per-shape GEMM tuning and winner selection | Retain LIE's original quantized loaders and W8A8/I8 or WMMA operands. Tune exact M/N/K and row groups; include pack, scale and scratch costs | PP P1 dense Q8/I8 costs 4.442 s; prior generic BK4 and BM256 experiments were inconclusive or spilled | Enumerate only shapes reached by the 16K trace. Build a small shape matrix, screen one tile per comparison, then keep winners per shape rather than setting a global tile |
| Q8 GEMV load/compute pipeline | Preserve GGUF Q8_0 weights and Q8_1 activation scales. Reuse the already connected independent block groups; transfer Kyojin's overlap schedule, not EXL3's int8 residual formula | AR TG P1: Q8 decode family is 3.774 s (38.1% of the profiled 9.899 s decode kernels); K=4096 alone is 1.737 s. Triple-group K4096 is locally compiled but not measured on the model | First measure K4096 group depth alone with PP as a guard. Then test 8192/16384 only if their disassembly shows useful independent latency to hide and resource use remains sound |
| Shape-specialized output tiles and split reductions | Adapt Kyojin's row grouping to LIE's actual IQ2/Q2 block stride, row tails and expert assignment map; include reduction/merge traffic | PP for expert GEMMs; TG for one-row expert vectors. Existing Q2-down BM256 showed context-dependent signs (−3.19% at 16K, +1.06% at 128K in one-shot screens) | Keep separate PP and TG tile choices. Recheck a tile at 16K and 128K before making it the default; do not infer long-context benefit from 16K |
| Fused/split attention with online softmax | Preserve DSA selected-key semantics and query/key indexing. Reuse Q/K tiles and PV fragments where their lifetime permits; count partial-output merge and LDS use | PP P1 sparse DSA PV 4.463 s and QK 2.184 s; AR DSA attention 0.968 s. PV LDS-double is a PP candidate; paired-head DSA previously measured +1.07% AR TG in a one-screen result | Resolve the PV screen evidence issue before qualification. Next prioritize 128K DSA index/score/PV profiling, then independently test query/key reuse, PV tile shape and split-key merge. Never transplant dense F16 attention as if it were the sparse path |
| GPU greedy selection and reduced host readback | Keep logits on device for argmax and only transfer the selected token/diagnostics. Preserve tie behavior and non-finite reporting | AR TG low priority: saved argmax gain was only +0.029%; MTP host readback can matter more because each verification has wider logits | Fold into a larger decode composition after Q8/DSA work. For MTP separately time device verify, accepted burst, correction/replay and host synchronization |
| MTP speculative verification | Implement draft-state and target-state advancement, accepted-prefix commit, mismatch correction and replay using GLM's embedded predictor | MTP TG only. The approximately 30–32 tok/s Kyojin figure is not comparable to LIE's 12.2 tok/s one-token AR | Complete state/partial-accept contracts first, then measure acceptance length and full end-to-end tokens/s at the same output length. Keep AR fallback and report both accepted tokens/s and generated tokens/s |
| KDA, mHC, routing and residual fusion | Move only the producer/consumer boundary that saves a materialized pass; retain each original Q2/Q8/BF16 format and update order | PP KDA is 3.929 s; mHC/residual 2.938 s. Previously measured KDA block-16 was +4.27% PP at 16K and +10.28% at 128K (one sample each). Decode mHC fusion was +4.65%/+4.69% TG at 2K/16K with flat PP. Prefill apply→mix fusion showed smaller positive PP results | Keep decode mHC decode-only and prefill apply→mix prefill-only. Compare each against the current composed parent, then test joint composition once; do not add historical percentages |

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

1. Qualify or reject the already-screened PV LDS-double candidate for PP only.
   The current diagnostic is +1.25% PP and effectively flat TG; it is the most
   promising just-measured PP increment, not yet a qualified result.
2. Measure IQ2 scale reuse alone, then build an original-IQ2 `mpw2`-style
   register ring and activation staging as separate toggles. Depth-two raw
   prefetch by itself has a small negative result and should not be silently
   composed back in.
3. Test dense Q8/I8 output-row reuse on the top measured shapes; tune exact
   tile combinations while retaining Q8 block-scale/activation-pack costs.
4. Re-profile DSA index and sparse PV at 128K. Index scores and sparse selected
   keys grow differently from dense matrix work; carry the winning shape only
   across contexts where it remains faster.
5. Apply the same reuse/row ownership method to Q2 down, original Q4_K and
   lower-cost KDA/mHC/routing passes. Consolidate only after each isolated
   change has a positive target-phase result.

### 3. AR TG wave: target repeated per-token costs

1. Screen Q8 K4096 triple-group lookahead, then Q8 K8192/K16384 only if the
   first test and codegen justify them. This attacks the largest measured TG
   family while leaving prefill dispatch unchanged.
2. Compose decode-only mHC fusion and paired-head DSA on one fixed current
   parent; their isolated gains were measured on older parents and cannot be
   summed.
3. Profile IQ2 vector, expert routing and DSA attention by tensor role. Reduce
   repeated block-scale/address work and activation delivery before expanding
   tiles; measure the full AR request to catch synchronization or merge costs.
4. Keep greedy selection/readback fusion as a low-cost composition item, not
   the primary route to Kyojin's MTP throughput.

### 4. MTP as a separate decode milestone

First make predictor state and target verification explicit. A target request
must commit the accepted draft prefix exactly once, correct the first rejected
token and leave both recurrent states aligned. Then record draft width,
acceptance length, verification cost, replay/correction cost and host/device
synchronization. Measure the same generated-token count as AR. This is the only
credible path to compare against Kyojin's speculative 30–32 tok/s; do not treat
it as a plain decode-kernel result.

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

The project is not at the target yet: the canonical 16K PP gap to 600 is
39.99% throughput, and no matched LIE 8K/32K/64K/256K curve or plain-AR Kyojin
reference exists. Small gains matter because the PP hot path has several
multi-second families and the TG path repeats its dominant work for every
generated token. The current evidence points to separate PP and TG policies,
not a single universal kernel configuration. Each newly measured positive
phase increment remains a candidate for that phase and can be composed after
its cost and interaction are understood.
