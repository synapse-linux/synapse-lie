<!-- SPDX-License-Identifier: MIT -->
# HC-down, SiLU and half publication — October21

The complete synthetic down/SiLU/narrow operator improves latency by1.861141%:
0.717854335->0.704494053ms,11/12measured pairs favorable. Exact activatedF32
and half outputs pass after correcting a compiler-induced rounding change.
Retain this positive component. R146 connects it to a diagnostic original-model
binary; R147 is the separately frozen matched model comparison. The component
result is not a PP/TG or task-quality result. The later
[normal R154 qualification](HC-DOWN-PRODUCT.md) admits the scoped automatic
ordinary-prefill route; the earlier component/diagnostic checkpoints below
retain their original decisions and failures.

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
warmups. At the component milestone, actual caller integration and matched model
qualification were still required. The diagnostic integration and R147 results
below subsequently complete that experiment; automatic admission remains open.
A one-row or MTP call cannot inherit this prefill result.

## Actual model caller integration — R146/R147

R146 carries semantic ordinary-prefill eligibility from the original session's
`ForwardBody` through both attention and FFN `HcMixPrepared` calls. C17 additionally
requires rows2048, originalF16 down/up, rank320, hidden2560, four streams and
HCwidth10240 under the existing raw-projection route. Rows alone do not admit
MTP/speculative/decode. Other callers retain the original default-false scope.
The candidate uses the same `PrepareHalfInput` stage-cache helper as the parent
Dense route, including a valid deferred-norm half cache; it does not force a
read of an unmaterialized F32 input. The borrowed output buffers, downstream
up/mix, injection, norm and error propagation remain unchanged. Enqueue failure
returns failure; it does not retry a partially submitted operator.

The diagnostic overlay is derived by the retained exact edit recipe; original
provider files stay unchanged. Six normal/ASan/UBSan/LSan HC tests pass. Observer
fixtures verify both private modes, invalid-mode refusal and failure propagation.
The linked model binary preserves all1,232parent device-function instances and
adds exactly the qualified epilogue function SHA256
`3842d13cb9aae92e723fd8ffc3055b656d7104a65776bca6ceb9c55b2536c106`.
This is a static inventory, not a selected model-kernel count.

The same diagnostic binary, SHA256
`1bd8af11b1e42725bd73daabe9b19c45c339487f015d5726ede2a11accc7c454`,
is used OFF/ON in R147. Its C17 wrapper records accepted original/fused calls
outside phase timing. These counters establish a reached API path; they are not
a rocprof device-launch trace. The diagnostic constructor requires a private
mode and is not suitable as a drop-in product binary. Normal product integration
and launch qualification remain separate admission work.

R147 plan SHA256
`45c6c87eb92f1c24e06ecfa413ca08f65459181c2740326b122e9db4e59ba981`
retains eight fresh-process ABBA+BAAB corpus walks:physical2/4/6/8K,
newPP2048/chunk2048/TG128,C1 AR,noMTP,capacity262273/YaRN2,
RAM0/liveOFF/SSD0/exact temporary checkpoints. Both modes use the same selected
buffered table I/O. No warmups or sample exclusions; frozen review checks exact
physical/output IDs, cache/token accounting and actual route counts. A completed
model result must be recorded before any throughput or promotion claim.

## R147 model result: numerical pass, throughput inconclusive

All eight walks and32original-model jobs pass. Every physical/output ID matches;
each walk records384accepted calls in the correct path and zero failures.
Frozen review, fresh local replay and77artifact hashes pass. No task-quality
assessment or model rocprof launch proof.

| Context | Control PP t/s | Candidate PP t/s | PP change | Control AR t/s | Candidate AR t/s |
|---:|---:|---:|---:|---:|---:|
|2048|1083.565|1250.292|+15.387%|27.9268|28.0074|
|4096|1179.468|1177.526|-0.165%|27.9670|28.0320|
|6144|1181.876|1411.556|+19.433%|28.0316|28.0562|
|8192|1455.808|1521.228|+4.494%|27.9441|28.0457|

These rates include every sample and are total tokens over total phase time.
Large intermittent PP stalls affect both modes. The control2K range is
672.662..1660.276tok/s and candidate716.819..1665.657. Small adjacent pair
deltas also have mixed signs. The positive aggregate cells do not establish
a kernel speedup; do not drop slow samples to manufacture one. Job and corpus
prefill intervals agree within microseconds, so the extra time is inside the
observed prefill interval. Its cause is not identified by this comparison.
Historical row-readiness evidence cannot automatically explain these episodes.

Keep the component-positive diagnostic and R136 product default. Next work
must establish actual device launches and attribute the current waiting/device
intervals before promotion. All per-arm samples and adjacent-pair deltas are
retained in the linked qualification record and local R147 report.

R147 strong`5c4e9b4302641350e8f8328f1461c56056bd9b1b689816166e151a3d7775f574`;
release`0f616260b969c06f8325099b2d6d52762e430ccf53a8e2a2e638037dbc864056`.
Two external owned scans are empty,KFD empty,modelstat and registry release
match. No owned job or future grant remains. Original-FD/GLM-off waivers apply
without a held-five-FD claim.

## R148 unchanged retry at owner request

Same binary, commands, cache, review and eight ABBA+BAAB walks as R147;
only identity, latest predecessor and authorization change. All32jobs,exact
IDs,384correct API calls per walk,77hashes and independent replay pass.

| Context | Control PP t/s | Candidate PP t/s | PP change | Control AR t/s | Candidate AR t/s |
|---:|---:|---:|---:|---:|---:|
|2048|1404.141|1561.671|+11.2189%|28.0457|27.9988|
|4096|1257.534|1565.636|+24.5005%|28.0853|28.0558|
|6144|1536.328|1537.151|+0.0536%|28.0865|28.0601|
|8192|1504.222|1519.122|+0.9905%|28.0819|28.0604|

All samples remain included. Control2K1009.866..1659.790 and candidate
1466.439..1658.400; control4K contains792.619beside1562..1564. The large
2/4K aggregate gains are confounded by these tails. At6K, all samples are
stable and the aggregate improves0.053586%,3/4adjacent pairs favorable; the
losing-0.008181%pair remains. Retain this small positive signal and the
qualified component. It does not establish a general model gain or explain
the repeated stalls. Product selection remains R136 pending actual device
launch/whole-chain attribution; no arbitrary minimum-gain cutoff is imposed.

Plan`8f976e67179a5d7a4556762602fa4effc653ea175ae733808cae2d3b24dd080c`;
strong`d46af4c2ff1e0f094d3624b0a813ac54b57a7da8c730882f5b82ecaf9e49336f`;
release`5247bd528e5d3c05cd3ad6647c6667a05bfe449a165dc40b4cad7faa397f76f2`.
External two owned scans empty,KFD empty,modelstat unchanged,registry release
matches. Standing original-FD/GLM-off waivers,no held-five-FD claim or future
grant. No owned GPU job remains. Complete samples are in the qualification
record and local R148 report.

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


## Actual model launch and current readiness attribution — R149/R150

The [current launch/readiness report](HC-LAUNCH-READINESS.md) closes the device
selection gate:96native HC-down,96SiLU and96half conversions become96fused
epilogues; every other prefill count is unchanged. Complete diagnostic kernel
sum82.271007->81.582026ms, with no throughput claim from the one profiled pair.
18original-model jobs,exact output witnesses,66hashes and independent host/CSV
replay pass. One reproduced4K+472.128ms episode localizes to+482.216ms data
readiness and+660.359MiB owned-process physical reads. Other episodes still need
their own evidence. Host and GPU time partitions close independently.
The positive component and actual-chain savings are retained; production R136
remains selected pending final admission. No MTP optimization is resumed.
[Qualification](../../../../../development/validation/qwen-hc-launch-readiness-2026-10-21.json).


## Normal shared-product follow-up — R151–R154

The [normal-product qualification](HC-DOWN-PRODUCT.md) completes the pending
admission:38original-model jobs,116hashes, exact outputs, normal host route
publication, actual96fused AR launches and native MTP exclusion pass. Shared
bench/server common archives are identical; HTTP inference is not assessed.
6K/8K PP improves0.109/0.251%,4/4adjacent pairs favorable at both;2K remains
inconclusive. Retain this small positive in qualified ordinary2048-row prefill;
MTP/decode/other shapes remain native. R152's stale observer-archive failure and
R153's linked-owner correction are preserved. Larger projection/readiness work,
broader-context/HTTP composition and2300PP/37AR targets remain open.
