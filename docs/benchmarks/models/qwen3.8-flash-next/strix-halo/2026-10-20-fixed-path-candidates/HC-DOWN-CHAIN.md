<!-- SPDX-License-Identifier: MIT -->
# HC-down, SiLU and half publication — October21

The complete synthetic down/SiLU/narrow operator improves latency by1.861141%:
0.717854335->0.704494053ms,11/12measured pairs favorable. Exact activatedF32
and half outputs pass after correcting a compiler-induced rounding change.
Retain this positive component. It is not yet connected to the original-model
runtime and is not a PP/TG or task-quality result. Native production selection
stays unchanged pending that integration and matched model qualification.

## Actual boundary and saving scope

The reached `Executor::HcMixPrepared` raw original-F16 path calls `Dense(down)`,
`SiluScale(lo,1/4)` and `NarrowActivations(lo,hc_gate,false)` before up/mix.
The candidate retains BM64/BN32/BK256,256threads, one LDS bank and two ordered
K16 accumulation chains. Its epilogue publishes the same activatedF32 plane
and RN-half plane directly. No weights, input preparation, recurrent state,
output ownership or normalization changes. C17 validates nonoverlapping borrowed
spans, rows96..8192, M320/K10240 and four streams before enqueue; it allocates
nothing. A successful HIP return is enqueue only, not completed publication.

The old R78 control attributes82.522189ms to96matrix calls and only0.869330+
0.704912=1.574242ms to the two following elementwise stages. Those are historical
costs, not fresh current-parent measurements or a promise to remove all82.52ms.
At PP2048, retaining finalF32/F16 while avoiding rawF32 store plus two reads
conditionally removes7,864,320logical bytes per call. That is not measured
DRAM traffic, a bandwidth ceiling or a predicted throughput gain. The complete
operator timer includes all three control kernels versus the one candidate;
no saving is claimed just from launch count.

The down numerical body is shared in `hc_down_f16_body.inc`, preserving its
upstream MIT notice in the includer and avoiding a second matrix implementation.
One original matrix function and seven exact parent activation functions are
preserved in the loaded fixture. Both matrix variants use138VGPR,50,688B LDS
and no private scratch/spills. SGPR22->26; kernarg44->60bytes. No measured
occupancy or achieved-bandwidth claim follows.

## Initial failure and exact correction

R144 exits1 before any timing:96rows pass;97rows have identicalF32 arrays but
half differences. ISA contains8`v_fma_mixlo_f16` instructions, directly narrowing
the SiLU numerator/reciprocal product and bypassing the parent's F32 rounding
before `NarrowKernel`. Retain the failed source/object,20hash-verified artifacts
and failed reviewer/launcher exits. Its first96-row full arrays and12FP64
witnesses replay; the failed97-row arrays were not archived by that first
harness. No full replay claim is made for the missing case. The fixture now
writes complete arrays before exactness assertions to preserve later failures.

An explicit VGPR rounding boundary after SiLU prevents the mixed-half FMA,
leaving8separate native RN conversions. The earlier final-chain-sum boundary
is also retained. Neither numerical limits nor reference arrays are relaxed.
R145 uses the same shapes, encoded inputs and timing protocol, with these
corrected instructions; all eight original GPU functions remain unchanged.
The first local fixture compile also failed due to an accidentally extended
comparison-helper signature; its log is retained. Correction happened before
any GPU admission and changed no numerical kernel.

## Qualification

- Six focused CPU CTests pass: HC binding/state, projection route and epilogue
  route, normally and under ASan/UBSan/LSan. No CPU model forward is used.
- Eleven deliberately bad checker controls reject incorrect selection, graph
  count, timing, F32/half bits, half conversion and independent FP64 outputs.
-15shape/pattern/replay cases plus3independent timing banks produce120complete
  F32/half array pairs. Guards, required half stores and inactive tails pass.
  Rows96/97/127/128/1023/1024/2047/2048/2049 include incomplete token tiles;
  zeros,cancellation-sign inputs and half subnormals remain covered.
-216independent FP64 dot/SiLU witnesses pass; max absolute discrepancy from
  their ideal reference is0.0000797153194. Exact-to-parent outputs remain the
  acceptance class.6,788,800half values also match independent IEEE rounding
  from the retained activatedF32 arrays.36one-bit array corruptions reject.
-18invalid bindings refuse without output stores. Three changed-input graph
  continuations preserve complete arrays. The graph has exactly3parent kernels
  and1candidate kernel with two distinct projection functions.
- Three distinct weights/input banks and separate outputs are used. Every
  recorded timing group replays its graph16times,48operator calls.168complete
  F32/half arrays after those groups match archived per-bank references. This
  does not claim capture of every intermediate overwrite in the16replays.

| Complete operator | Parent | Fused | Change |
|---|---:|---:|---:|
| Mean latency |0.717854335ms|0.704494053ms|-1.861141%|

| Round | First | Parent48calls ms | Fused48calls ms |
|---:|---|---:|---:|
| 0 (warmup) | parent | 33.6245842 | 32.6125679 |
| 1 (warmup) | fused | 33.8742142 | 33.6127052 |
| 2 | parent | 34.4705582 | 33.9808960 |
| 3 | fused | 34.1369286 | 33.8390541 |
| 4 | parent | 34.5792389 | 33.4399872 |
| 5 | fused | 34.0821266 | 33.4961891 |
| 6 | parent | 34.6511574 | 33.7132187 |
| 7 | fused | 34.3367653 | 33.5852242 |
| 8 | parent | 34.7548752 | 33.6807404 |
| 9 | fused | 34.5445213 | 34.3011665 |
| 10 | parent | 34.7065163 | 33.7881355 |
| 11 | fused | 34.1187668 | 34.3405228 |
| 12 | parent | 34.7538376 | 33.6477051 |
| 13 | fused | 34.3488045 | 33.9757347 |

All samples are retained, including the one regressing pair and both marked
warmups. The positive component still needs actual model caller integration,
semantic ordinary-prefill selection, downstream up/mix cost and matched
PP2048/chunk2048/TG128 corpus walks before automatic default admission.
A one-row or MTP call cannot inherit this prefill result.

## Retention and retirement

R144 strong `c8985e6e8c3f426beca5b8d867644db661d1690f9c77182ff6f775fb614be2d9`,
release `e7f80563b37dd92ae8d58b33287c6b170e5c226e26bd0edc026d67e7517d012f`.
Its numerical failure and successful independent retirement are separate.

R145 plan `9641f40603affdf334449a6ccac49cb25d68c74b89120a60bc650ab30bb4407c`;
strong `6f63b7536e0f736cffa4f4dad46b7f5ea12b9d7ca60ecb2d1b635f8e9b073fac`;
release `bfcfc85ea0841691558cb36c321839327127788b3a7cbfdee39cd121e9ec2fe5`.
Fixture,review and launcher exit0.20hashes verify:19local, the complete raw
gzip retained remotely. A fresh GPU-masked CPU replay reads all raw arrays and
reproduces frozen review. Two external scans find owned PID/start/groups absent
and KFD empty, with modelstat and registry release unchanged/matching. Standing
original-FD/GLM-off waivers apply without a held-five-FD assertion. No model
inference,remote build/install/tuning/model hash/mutation/cleanup,future grant
or new window. No MTP,concurrency,long-context or task-quality qualification.

[Qualification record](../../../../../development/validation/qwen-hc-down-chain-2026-10-21.json),
[provenance](../../../../../../third_party/gufo/qwen-hc-down-chain.json).
Evidence is under `evidence/q2-ar-prefill-recovery-20261019/r143-hc-down-chain/`,
`r144-hc-down-chain/` and `r145-hc-down-chain/`.
