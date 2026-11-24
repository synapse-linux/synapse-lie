<!-- SPDX-License-Identifier: MIT -->
# Q2 feature64 complete GPU operator — R810

**Correctness passes;retain native BM128.** The BM64/four-wave candidate is
slower in all12measured pairs across both512expert routing distributions.
No selected normal source,model artifact,AR,MTP or quality gate changes.

| Distribution | Native ms/call | BM64 ms/call | Latency change | Faster pairs /6 | Native-first change | Candidate-first change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced_512_experts_20480_rows | 2.927596 | 2.997253 | +2.379329% | 0 | +3.102409% | +1.661683% |
| skewed_512_experts_15476_rows | 2.938072 | 3.015013 | +2.618753% | 0 | +1.619595% | +3.617077% |

Each distribution has8predeclared alternating AB/BA pairs:first2warmups,
then6measured pairs with3pairs per order. Two conditioning calls precede
8timed complete consumer calls per arm. Host stream-synchronized wall time
includes the complete unchanged consumer enqueue/synchronization boundary.
It is not an internal kernel-event timer,model PP/TG or physical bandwidth.
All16rows and sample ranges remain in the CSVs;none are filtered by sign.

The imported native R757 routed object/image stays exact. The saved R809
client uses the R808 compiled candidate;there is no numerical or host rebuild.
Original Q2_K bytes,logicalK640/storedK768,BN48/BK2,ordered WMMA/F32 arithmetic,
original operand/output rounding and12argument ABI are retained. The sole
feature/workgroup axis is BM128/block256 toBM64/block128. Actual static VGPR
96to103,instructions2641to2732,LDS18560to12416 and doubled source activation
requests are recorded in R803/R809. Those tradeoffs do not isolate which
hardware effect causes this latency loss;occupancy/DRAM traffic is unmeasured.

## Complete numerical and runtime evidence

The saved qualifier completes33asymmetric cases:every retained output bit
is compared with the imported native output,including full guards/required
stores/finite values,tail descriptors,misaligned half output and independent
zero-input rows. Total compared bytes are1,903,382,658per arm,not sampled
arrays. All1056independent encoded FP64 witnesses pass. Three graph replays
change inputs;the reader verifies native20x657/block256 versus private40x657/
block128,the native-to-private dependency edge and all12borrowed argument
values. Native and private functions are distinct. Actual loaded storage
matches both complete expected images exactly,including the native2,173,616
byte image;the extraction sentinel is not linked or run.

The original GPU client,independent remote review and keeper/SSH driver exit0.
Collection verifies37/37artifact hashes,including the complete original
compressed arrays. A separate local GPU-masked CPU replay rehashes all37
inputs and reproduces the entire frozen review object exactly,including full
arrays,FP64,graphs,loaded-image records and timings. It uses the already
available NumPy cache,no dependency installation. The first local preparation
failure due to omitting that cache path is retained;it staged or ran nothing.
The139inherited/new reader refusal cases and59scope/transport controls pass
before admission;the actual child-exit7 CPU control preserves failure.

Remote peaks are CPU70.125C/GPU52C. The local collection CPU guard peaks80C;
local replay71.125C,below its98C limit. No model payload is read or hashed,
no model inference,build,installation,tuning,foreign cleanup or default change.
All model files are stat-only checked. The original Mini remains closed11/19;
these synthetic numerical results do not revise its task outcomes.

## Decision and next ranked work

There is no positive measured distribution to select here;keep native for
both. This does not discard the separate R806 four small positive Q8 cells.
The current selected normal remains R757 with its existing qualified gains.
Do not run a full-model comparison for this losing variant or repeat the
already recorded old BM256512expert/model negative unchanged. A future
algorithm variant must state a distinct,priced hypothesis and current source.
The next inspected target is the existing R802 dense-F16 SSM prefill leaf
(149.622449ms per chunk2048,36calls/chunk),one of the largest current costs.
No new dense-F16 source or performance claim is introduced by this report.

The2300PP/37ordinary-AR objective remains open. No new model PP/TG value is
produced. See [actual build and original-control custody](Q2-FEATURE64-PREPARATION-R803.md).

## Scope and retirement

Plan`b10fe382d459bd58e7897b83fe7c730b37d1e290f6c4c4b5e8c7a20d78692c17`;release at`2026-11-06T16:58:13.970656+00:00`.
Strong`0a986f9e88b2dc0c6031cf317199a77669f9ba3488dd502bc4141441ca66e1a2`;
release`2f0997fba254ed4f8b83fe38dbad258c3fed291064b14a5e7382c4e7648964fd`.
Two independent external scans find owned PID/start/groups and KFD empty,
unchanged boot/model stat and exact registry/receipt links. Owner-waived
leases=[]/ports=[]remain;no waived lock or port-scan claim. No owned job,
waiter,reservation or future grant remains. A later GPU window requires fresh
frozen admission/live gates.

Evidence:`evidence/q2-ar-prefill-recovery-20261019/r810-q2-feature64-operator/`:
`analysis.json`,`verification.json`,`local-full-array-replay.json`,
`timing-cells.csv`,`timing-rounds.csv`,the original review/strong/release and
external scans. Full2GBcompressed synthetic array collection stays local,
not in Git. Source/CPU preparation and all original command exits remain.
