<!-- SPDX-License-Identifier: MIT -->
# R713: actual masked-QK attention GPU comparison

The private R712 compact-mask query-tag candidate passes full exact numerical/
FP64,graph/image,saved CPU replay and retirement gates. Complete operator means
improve on all four saved-actual masks and three identical-mask depths; the
identical256K case regresses. Retain the small positives for the shared-core
model gate with that counterevidence. Normal R654 remains unchanged; there is
no new original-model PP/TG or task-quality result.

| Depth | Mask | Native ms | Candidate ms | Latency change | AB | BA | Faster pairs |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8192 | retained-actual-ordinal0 | 10.373546 | 10.330607 | -0.413925% | -0.346780% | -0.480718% | 4/4 |
| 8192 | identical | 6.017987 | 6.012637 | -0.088894% | +0.479021% | -0.652598% | 2/4 |
| 32768 | retained-actual-ordinal0 | 14.178169 | 14.124581 | -0.377964% | -0.068223% | -0.688127% | 3/4 |
| 32768 | identical | 6.021477 | 6.001267 | -0.335626% | +0.217253% | -0.886671% | 2/4 |
| 131072 | retained-actual-ordinal0 | 17.479095 | 17.262171 | -1.241052% | -0.996348% | -1.485092% | 4/4 |
| 131072 | identical | 6.240971 | 6.215132 | -0.414022% | -0.328983% | -0.499953% | 2/4 |
| 262144 | retained-actual-ordinal0 | 16.541860 | 16.430892 | -0.670832% | -0.641715% | -0.699920% | 4/4 |
| 262144 | identical | 6.342528 | 6.365998 | +0.370037% | +0.908173% | -0.166193% | 2/4 |

All96 event/wall samples, including32 predeclared warmups, remain in the
[sample CSV](ATTENTION-QK-TAGGED-R713-SAMPLES.csv). Each cell uses one full
2048-row attention call/event, four warmups then two ABBA blocks. These are
complete compaction/K/V/QK/softmax/PV/output times, not isolated WMMA timings.
No average pools different masks or depths; transfers, CPU oracle and archive
work are outside the event. Saved real masks are the hash-bound R428 ordinal0
inputs also used by R639; this is historical fixed-operand replay, not a new
current-model routing histogram or throughput measurement.

## Actual numerical and launch qualification

All23 complete array records contain101117952 output elements. Parent and
candidate compare bit for bit, including sign/zero bits; input immutability,
guards, deterministic replay, last-group ownership and184 invalid descriptor
refusals pass. Three changed-input graph replays bind both actual functions,
grids,256-thread blocks and all ten real arguments. FP64 checks cover every
nontimed row and first/middle/last rows of timed cases; the independent Python
formula reproduces each saved C++ FP64 witness within1e-11. This is the retained
WMMA contract, not original-F32 fidelity or general model/task quality.

The exact R712 candidate and selected R654 parent objects are linked without
numerical recompilation. Complete loaded images match their frozen expected
bytes. Shared source keeps four-query K/V reuse, order, mask/tail rules,
softmax/PV and all seven block-barrier sites. Only eight QK WMMA and16 K-fragment
LDS-read sites are conditionally bypassed; the six PV sites remain outside the
branch. [Implementation/CPU/static scope](ATTENTION-QK-TAGGED-PREPARATION-R712.md).

Fixture, frozen reviewer, driver, collector and exact saved CPU replay exit0.
All36 artifact hashes verify;35 metadata/image files are collected locally.
The1086929404-byte uncompressed full-array archive remains retained remotely,
hash-bound and outside Git. The reader rejects49 defects per normal/host-
sanitized exact mode, including one-ULP and signed-zero errors that the old
tolerance would accept. The legacy one-query47-control test also passes. The loaded-image reader rejects16 synthetic envelope defects;
retained lifecycle helpers pass60 method/failure/stage and20 fresh-state controls.

## Decision and evidence limits

This implementation derives visibility once per source word during existing
compact-list emission. Its four flags use unused high bits of the original
block IDs; no extra LDS or per-key-tile global mask producer is added. Every
original ID/order and K/V/softmax/PV operation is retained. Wide bitmap masks
run native QK unconditionally. The changed integer work/schedule and QK pruning
are the admitted single algorithmic hypothesis; no dynamic counter ledger
isolates their individual contributions to the observed timing differences.
The kernel's lower VGPR count does not establish an occupancy or speed cause.

All eight means,order strata and slow samples remain. The identical256K loss
is not hidden by pooling workloads,rerunning unchanged trials,discarding small
positives or fitting a context cutoff. R711's per-key-tile-probe regression
remains preserved as a distinct implementation result. The new candidate is
retained for shared-core model qualification with the wide-mask counterevidence.
No default switch or model acceleration is claimed. Latest original-model
corpus-walk remains R702 through256K; PP2300/ordinary-AR37 remain open and MTP
optimization stays paused.

## Closure

Plan `1d5d62d1e7f89c5f8f1be82869f8b49dbec92bb6687621b0c18676363d93717d`; strong `0c6bce6d7e1fffeaa0c75b435fd6db1313f889b4f72841ade4a2c3c7e23d10ff`; release `34de3b1fd1dcfc6dfce168906e615f903311f9df7d7f709039847d626d640bc0` at `2026-11-01T04:54:33.037421+00:00`.

Sampled whole-fixture CPU/GPU peaks 52.750/60.000 C, CPU limit100 C; samples are not event-aligned. Driver28.020s.

Two external scans verify owned PID/start/groups absent,KFD empty, unchanged
boot/model metadata and exact registry/receipt links. Owner-waived leases=[]
and ports=[]; no five-lock/port action is claimed. Scans precede saved CPU
replay; no later live scan is asserted. No owned job/waiter/reservation/future
grant remains, and no model inference/remote build/install/tuning/conversion/
model hash/foreign cleanup occurred.
