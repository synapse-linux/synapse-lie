<!-- SPDX-License-Identifier: MIT -->
# R730: actual GPU test of complete-chunk attention specialization

The R728 private specialization has now run on the gfx1151 GPU. Numerical,
changed-input graph, complete loaded-image, independent full saved-array CPU
replay and retirement checks pass. Performance is mixed. Both256K masks improve
in both order strata;the128K retained-real mask regresses in both. Retain every
result for the shared-core original-model comparison. Normal R718 is unchanged;
there is no new model PP/TG, MTP or task-quality measurement.

| Context | Mask | Selected parent ms | Candidate ms | Latency change | AB | BA | Faster pairs |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8192 | retained-actual-ordinal0 | 10.342055 | 10.339294 | -0.026694% | +0.215468% | -0.268311% | 1/4 |
| 8192 | identical | 6.007956 | 6.010676 | +0.045271% | +0.692245% | -0.600745% | 2/4 |
| 32768 | retained-actual-ordinal0 | 14.084378 | 14.094178 | +0.069579% | -0.328039% | +0.468527% | 2/4 |
| 32768 | identical | 6.023986 | 6.005546 | -0.306108% | -0.910031% | +0.302671% | 1/4 |
| 131072 | retained-actual-ordinal0 | 17.240588 | 17.256657 | +0.093204% | +0.099428% | +0.086967% | 2/4 |
| 131072 | identical | 6.273199 | 6.258909 | -0.227792% | +0.133319% | -0.590295% | 2/4 |
| 262144 | retained-actual-ordinal0 | 16.520806 | 16.486607 | -0.207010% | -0.169024% | -0.244929% | 4/4 |
| 262144 | identical | 6.458415 | 6.379037 | -1.229063% | -1.071627% | -1.386174% | 4/4 |

Negative latency change means faster. Each cell is one complete2048-row
attention operator including mask compaction,QK,softmax,PV and output. Four
predeclared warmups precede two ABBA blocks;all96 device-event/completed-wall
samples remain in [the CSV](ATTENTION-CHUNK2048-R730-SAMPLES.csv). No pooling
across contexts/masks,discarded slow sample or fitted context cutoff. Transfers,
CPU oracle,allocation and archive work are outside the operator event. The
retained real masks are historical R428 ordinal0 operands,not newly captured
R718 routing. These milliseconds cannot be relabeled as model token rates.

## What actually passed

All29 full output pairs contain176615424 values and match bit for bit,
including signed zero. The original23cases and96timings remain;only six extra
full2048 graph cases are added,three early and three late. Nine changed-input
replays bind actual functions,grids,blocks and all ten explicit arguments.
Small/partial/last-only calls use the exact selected fallback. Input immutability,
output guards,deterministic replay,final-group ownership and232malformed-view
refusals pass. All original FP64 witnesses remain;the six added full-chunk graph
cases check rows0/1024/2047. The independent Python oracle reproduces the C++
witnesses within1e-11 and both outputs pass the original1e-3abs/rel bound.
The exact-to-parent contract does not establish original-F32 equivalence or
model/task quality.

The actual R718/R720 tagged parent and exact compiled R728 candidate objects
are imported without numerical recompilation. R729 builds only the host/C17
qualifier and passes seven CTests,including normal/ASan/UBSan/LSan checks.
Both whole embedded images and all four device function bodies remain exact.
The actual loaded images are also captured and verified after GPU execution.
[R728 implementation/static evidence](ATTENTION-CHUNK2048-PREPARATION-R728.md).

The GPU command, frozen reviewer, driver, collection, external verifier and
post-release complete CPU replay exit0. All37artifact hashes verify;36metadata/
image files are collected locally. Full arrays remain hash-bound on .157 and
outside Git. CPU tests cover61extended-log defects,16loaded-envelope defects,
60scope/stage/failure controls,plus the unchanged47legacy/49tagged reader
controls and source/entry/composition CTests. None of those CPU tests substitutes
for this actual GPU test.

## Decision

The single axis remains compile-time query geometry2048/0. Arithmetic,stored
precision,mask/tag order,softmax/PV,sevenbarrier sites and ABI remain unchanged.
The static15-packet reduction is not identified as the cause of any timing
change. Most cells change with order,while256K improvements and128K real-mask
loss remain visible. No arbitrary gain floor or context cutoff is introduced.
A shared-core ordinary-prefill original-model comparison is still required
before default promotion;HTTP/MTP integration is not inferred. Latest complete
model curve remains [R720](ATTENTION-TAGGED-NORMAL-MODEL256K-R720.md),normalR718
selected,MTPoptimization paused,PP2300/ordinaryAR37 target still open.

## Closure

Plan `1084323ec9679f7ef59042af1de1009246f5a022a7a30e3d039cd4782508184c`; strong `8373ecfd3253c1e6d54ddeb07b806d0c8476184f88d743f204eb78ebf71cbb29`; release `171295fa4edab7be3d933f495a52ad3ec4084879b80f54995297edd4d9bca01b` at `2026-11-05T11:29:51.571837+00:00`.

Full raw archive 1894500292bytes;driver38.020s;whole-fixture sampled CPU/GPU peaks53.875/57.000C,CPU100C limit. Samples are not event-aligned.

Two external scans verify owned PID/start/groups absent,KFD empty,unchanged
boot/model metadata and exact registry/receipt links. Owner-waived leases=[]
and ports=[];no lock reacquisition or port scan claimed. Scans precede saved
CPU replay;no later live scan asserted. No owned job/waiter/reservation/future
grant remains. No model inference,remote numerical build,install,tuning,model
payload/hash/conversion,foreign cleanup,deployment,merge or push occurred.
