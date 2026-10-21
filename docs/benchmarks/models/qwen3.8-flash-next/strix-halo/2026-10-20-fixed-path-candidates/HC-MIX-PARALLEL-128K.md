<!-- SPDX-License-Identifier: MIT -->
# HC publication through 128K — October21

The candidate preserves original-model outputs and selects the qualified HC
kernels at every tested depth. The HC target chain is faster in all 64profiled
cells, saving1.773–3.471 ms. Unprofiled end-to-end prefill is mixed:37 positive
and27 negative depth cells. The candidate remains default OFF. Neither the
positive target measurements nor a few favorable contexts establish a global
model speedup. Keep the positive component for investigation of the larger
exposed dependency cost below.

## Matched throughput

The same saved `synapse-lie-bench` is used in both arms. Common command:

```sh
synapse-lie-bench --suite corpus-walk-core \
  --model <read-only-model> --tokens-file <fixed-corpus-IDs> --output <run.jsonl> \
  --ctx-alloc 262273 --ctx-start 2048 --ctx-max 131072 --step-incr 2048 \
  --prefill-chunk 2048 --gen-tokens 128 --users 1 --warmups 0 --repetitions 1 \
  --kv-cache-ram-mb 0 --kv-live-session-cache off --restore auto \
  --ignore-eos --rope-scaling yarn2
```

The internal selector is `LIE_DIAG_HC_MIX_PARALLEL=0` for control and `=1` for
candidate. Fixed environment and exact commands are retained in the validation
record. The two diagnostic profiler walks use TG1 and never enter the table.

Same saved binary SHA7ebfe634f2c6, internal HC publication OFF/ON only. Previous
admitted optimizations stay ON. Canonical shared-core corpus-walk-v2,
PP2048/chunk2048/TG128,C1AR,noMTP,capacity262273,YARN2,RAM0/liveOFF/SSD0,
exact prefix snapshots.64depths2048..131072 by2048. Each point measures2048new
physical prefill tokens over the restored prefix. Two declared complete warmup
walks precede four measured ABBA walks; two samples per arm/depth, no exclusions.
Rates are work divided by summed core phase time. Profiled runs are separate.
Each depth consumes a different next corpus chunk, so this is not an isolated
context-length experiment or a set of interchangeable repetitions.

| Context | Control PP | Candidate PP | PP change | Control AR | Candidate AR | AR change |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 1081.300 | 1068.122 | -1.2187% | 27.5436 | 27.4460 | -0.3542% |
| 4K | 1510.831 | 1529.455 | +1.2327% | 27.7310 | 27.7645 | +0.1207% |
| 8K | 1482.882 | 1494.413 | +0.7776% | 27.5517 | 27.6254 | +0.2678% |
| 16K | 671.689 | 684.271 | +1.8732% | 27.7060 | 27.5912 | -0.4142% |
| 26K | 664.786 | 656.325 | -1.2727% | 27.4776 | 27.1166 | -1.3136% |
| 32K | 669.118 | 668.400 | -0.1073% | 24.7938 | 27.5206 | +10.9979% |
| 64K | 801.571 | 802.993 | +0.1774% | 27.2220 | 27.2462 | +0.0890% |
| 86K | 839.307 | 817.287 | -2.6236% | 27.0119 | 27.0021 | -0.0364% |
| 96K | 828.145 | 825.289 | -0.3448% | 26.8882 | 26.8922 | +0.0148% |
| 128K | 836.572 | 819.682 | -2.0189% | 26.6018 | 26.6051 | +0.0125% |

[All64cells, individual PP/AR samples, spreads and adjacent pairs](HC-MIX-PARALLEL-128K.csv).
[Rate and delta plot](HC-MIX-PARALLEL-128K.svg).

Only 8 PP cells have both candidate samples above both controls; one (86K) has
both below both controls; 55have overlapping observed ranges. These are sample
relations, not confidence bounds. The slowest candidate cells are26K: 656.325,
22K: 660.533,30K: 667.140 and28K: 667.328 PP. The largest observed relative PP loss
is 86K(-2.6236%);128K is-2.0189%,126K-1.9306%,106K-1.8596%. All are retained.

At 2K the measured controls are 1566.440/825.603PP and candidates 1370.425/875.086.
The excluded declared warmups are 1643.444/1623.615PP. Their values are retained
separately, never substituted for measured samples. The 2K aggregate is therefore
not a stable comparison to the historical 1630-class reference. The 32K AR mean
also contains a slow control; its+10.998% candidate difference is not a decode
optimization. Source excludes the new kernels from decode and trace counts
match. No measured sample is deleted to improve the presentation.

## Actual work and qualification

All 512 original-model jobs complete:128 declared warmup,256 measured and128 TG1
profile jobs. All physical inputs and generated IDs match across arms at every
depth; the first four depth outputs also match the retained R202 witness.
36 component cases,108 complete array pairs,576 FP64 witnesses,changed-input graphs
and captured function/geometry checks pass through the production C wrapper.
Two traces verify 3072 raw and 2944 deferred parallel calls,128 native raw calls
remaining and zero parallel decode calls. All other per-depth launch counts
match. Exact per-kernel deltas close total kernel-sum deltas at every depth.

At 128K the target chain falls 85.663727->83.362992ms(-2.300735ms). The entire prefill kernel sum falls 1552.805271->1547.312707ms(-5.492564ms), but their spans still contain923.312/962.681ms not covered by kernel intervals. Profile event times are not used in the throughput table.

## Larger exposed dependency

The lowest throughput is not explained by attention compute alone. At 26K, control kernels total 1423.136ms while their span is 3147.049ms; candidate kernels total 1417.744ms while their span is 2875.802ms. Gap sums are 1723.913/1458.058ms. The largest single gaps are 1610.970/1411.543ms, consistently between `HcCombineVec4Kernel<float>` and `NarrowKernel<half>`. At 128K the same boundary accounts for 917.985/957.296ms. Every exact gap and adjacent kernel is retained in the linked validation record.

The shared executor's PLE path waits for n-gram rows, uploads them, then narrows
and projects them. This identifies the dependency boundary to instrument; it
does not prove which portion is disk I/O, encoded-row decode, locking, upload,
page faults or scheduling. The next discriminator uses the existing C17 row
completion submitted/ready timestamps and read/cache counters, plus measured
wait/upload API intervals. Do not change benchmark, arithmetic or template
selection to hide the pause. A new attention kernel is not justified by this
unattributed interval.

## Closure and limits

Frozen review, launcher and independent CPU replay exit 0; 94artifact hashes
verify (93 locally,the retained full array archive independently on the remote).
Two external scans confirm owned identities/groups absent,empty KFD,unchanged
model metadata and matching release registry tail. CPU 94.125 C / GPU 82 C maxima;
no clock/power tuning. Standing original-five-FD waiver applies, without a
held/released-FD claim. Strong closure
`e06cd2d0e56c4f0346aa59d70a0156edaaa4121508ff7b1af79134f0c6b2f9b7`, release
`56986af09e7eec358fff12114d181ec885b3925dfda8885a693a582f88bccbf2`.
No owned job/waiter/reservation or future grant remains. MTP,256K,concurrency,
HTTP and task quality are not qualified by this window. The runtime plan
observer remains dense-only; broader HC selection observability is still open.

[All64cells, attribution, source/module binding, gap localization and receipts](../../../../../development/validation/qwen-hc-mix-parallel-128k-2026-10-21.json).
