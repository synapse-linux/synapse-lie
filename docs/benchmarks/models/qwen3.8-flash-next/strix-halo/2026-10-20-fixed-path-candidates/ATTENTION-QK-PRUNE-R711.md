<!-- SPDX-License-Identifier: MIT -->
# R711: actual masked-QK attention GPU comparison

The private R710 shared-body candidate passes full exact numerical/FP64,
graph/image, saved CPU replay and retirement gates. Its complete operator is
slower in all eight workload cells and both order strata. Keep this concrete
predicate-per-tile instance OFF. Normal R654 is unchanged; there is no new
original-model PP/TG or task-quality result.

| Depth | Mask | Native ms | Candidate ms | Latency change | AB | BA | Faster pairs |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8192 | retained-actual-ordinal0 | 10.379803 | 11.607651 | +11.829206% | +11.925913% | +11.732142% | 0/4 |
| 8192 | identical | 6.024965 | 6.162291 | +2.279283% | +2.774237% | +1.786758% | 0/4 |
| 32768 | retained-actual-ordinal0 | 14.148446 | 16.447947 | +16.252679% | +16.334652% | +16.170639% | 0/4 |
| 32768 | identical | 6.046394 | 6.199101 | +2.525582% | +2.904939% | +2.148667% | 0/4 |
| 131072 | retained-actual-ordinal0 | 17.457402 | 20.302478 | +16.297248% | +16.555852% | +16.038332% | 0/4 |
| 131072 | identical | 6.247409 | 6.440364 | +3.088559% | +2.624579% | +3.554051% | 0/4 |
| 262144 | retained-actual-ordinal0 | 16.496926 | 19.267094 | +16.792024% | +16.706510% | +16.877574% | 0/4 |
| 262144 | identical | 6.331258 | 6.475513 | +2.278471% | +1.716445% | +2.846986% | 0/4 |

All96 event/wall samples, including32 predeclared warmups, remain in the
[sample CSV](ATTENTION-QK-PRUNE-R711-SAMPLES.csv). Each cell uses one full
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

The exact R710 candidate and selected R654 parent objects are linked without
numerical recompilation. Complete loaded images match their frozen expected
bytes. Shared source keeps four-query K/V reuse, order, mask/tail rules,
softmax/PV and all seven block-barrier sites. Only eight QK WMMA and16 K-fragment
LDS-read sites are conditionally bypassed; the six PV sites remain outside the
branch. [Implementation/CPU/static scope](ATTENTION-QK-PRUNE-PREPARATION-R710.md).

Fixture, frozen reviewer, driver, collector and exact saved CPU replay exit0.
All36 artifact hashes verify;35 metadata/image files are collected locally.
The1086929404-byte uncompressed full-array archive remains retained remotely,
hash-bound and outside Git. The reader rejects49 defects per normal/host-
sanitized exact mode, including one-ULP and signed-zero errors that the old
tolerance would accept. Legacy one-query47-control and wave49-control tests
also pass. The loaded-image reader rejects16 synthetic envelope defects;
retained lifecycle helpers pass60 method/failure/stage and20 fresh-state controls.

## Decision and evidence limits

The predicate, branch, added16B LDS and altered machine schedule can oppose
the eliminated QK work. Different mask cases show different regressions, but
no dynamic stage-cost/counter ledger identifies their individual causes.
Zero scratch and slightly fewer VGPRs are not performance proof. Source WMMA
invocation savings are not converted into predicted milliseconds or bandwidth.
No minimum-gain floor is applied and no context selector is fitted. R432's
QK-pruning algorithm is not permanently vetoed by this implementation result.

The next distinct proposal is to reuse visibility metadata already available
while compacting the mask, avoiding these per-tile probes. It is not implemented,
tested or admitted by this record. No unchanged model retry follows this negative
operator result. Latest original-model corpus-walk remains R702 through256K;
PP2300/ordinary-AR37 remain open and MTP optimization stays paused.

## Closure

Plan `69ae6c9c991ff71fe9390e1d81216e325e1ff1d1ca213bd3ec4444cffbacf57c`; strong `cf91e23a076c43b456a78053009f48636f7a2f4fba320b02cd039a2f02d24e0d`; release `ba7e6ed35c7f04bd03e0aaf2d0246377dd3a1348051ce977182509ad6578d8cd` at `2026-11-01T04:35:41.635674+00:00`.

Sampled whole-fixture CPU/GPU peaks 53.875/59.000 C, CPU limit100 C; samples are not event-aligned. Driver29.817s.

Two external scans verify owned PID/start/groups absent,KFD empty, unchanged
boot/model metadata and exact registry/receipt links. Owner-waived leases=[]
and ports=[]; no five-lock/port action is claimed. Scans precede saved CPU
replay; no later live scan is asserted. No owned job/waiter/reservation/future
grant remains, and no model inference/remote build/install/tuning/conversion/
model hash/foreign cleanup occurred.
