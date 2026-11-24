<!-- SPDX-License-Identifier: MIT -->
# Q8 K cooperation in the shared executor — R163/R164

The real-model candidate improves ordinary AR decode by0.747–0.779% through8K,
with all16adjacent timing pairs favorable. Exact outputs, prefill/MTP exclusions,
and actual kernel selection pass. Retain and admit this small positive; no
minimum-gain threshold rejects it. R163 was diagnostic at this checkpoint. The later
[normal-default qualification](Q8-K-PRODUCT.md) closes that delivery gate.

|Physical context|Reference PP t/s|Candidate PP t/s|PP change|Reference AR t/s|Candidate AR t/s|AR change|
|---|---:|---:|---:|---:|---:|---:|
|2048|1664.715|1663.628|-0.0653%|28.0624|28.2721|+0.7471%|
|4096|1567.528|1567.411|-0.0075%|28.0658|28.2844|+0.7788%|
|6144|1541.087|1542.045|+0.0621%|28.0699|28.2832|+0.7599%|
|8192|1523.000|1523.115|+0.0075%|28.0626|28.2753|+0.7579%|

Four samples per mode at every frontier; all are retained. PP ranges overlap
at all four frontiers, with no consistent direction. Report the small negative
PP cells rather than replacing them with zero. This evidence does not establish
universal no-regression,2300PP/37AR,task quality or the later composition at256K.

## Actual call chain and admission boundary

The earlier R162 component retained each original lane's ten FMA updates and
32lane reduction while two producer waves supplied its individual Q8 products.
The old `ordinary_decode` argument reached vocabulary selection but not the
stacked SSM/attention inputs. R163 now carries an explicit session predicate
from `ForwardBody` into both `LinearAttention` and `Attention`, then into their
stacked-input Dense calls:

```
ordinary_decode && !session.mtp_enabled_ && !speculative && !prefill_phase
```

C17 owns the Q8_0 singleton K2560/M16384-or13312 predicate. Other methods and
batch callers retain a false default. The internal diagnostic is compiled
only for gfx1151 and selected only by the candidate command. Native prefill,
MTP/speculation,other shapes and unsupported devices remain separate paths.
No allocation, synchronization, new model math or post-enqueue fallback is
introduced by the host bridge.

The C17 observer appends route10 for the exact original-Q8 semantic-decode
roles `ssm.input.stack` and `attn.qkv.stack`. It rejects a matching shape under
the wrong role,source type,phase or row count. The static storage-policy ID and
existing request/plan layouts remain unchanged. Host counters describe API
submission, not GPU graph-replay counts; actual device selection is measured
separately below.

## Source, linked archives and preserved failures

Common/base/native-MTP recipes preserve their existing attention signatures.
Their final composed executor/header equal the exact selected R153 source plus
only these declared edits. Three C17/observation-scope tests pass normally and
under ASan/UBSan/LeakSanitizer; two source compositions pass:8test executions.

An initial broad header anchor matched two declarations; a subsequent
native-only anchor did not match the base signature. Both source checks failed
before GPU work. The explicit signature recipes correct that mismatch. The
first diagnostic link also exposed the old `batch.cpp` caller object after
the private method signature changed. Recompiling that caller with its native
false default resolves the link; no batch algorithm is altered. A local test
driver expected five tests while its scope regex selected four; the actual
four passed, and the missing scope plus sanitizer checks were then completed.
All failures and actual exits remain retained.

The actual product preserves all1233parent GPU function bodies and adds exactly
the R162-qualified candidate body. Fixture linkage exercises the real provider
and matrix archive order; both copies contain the updated C17 observer and the
link map selects it. Bench and server link identical common archives and the
same complete HIP module. Masked server help is not HTTP/model-serving evidence.

Reference R153 SHA:
`78e1641b8dea12973ab7049052c99235e22d2c99ec523b0e1b226ffb38d1735c`.
Diagnostic R163 SHA:
`dbac8fd49cd30771c3b5fdc422aeba4734520a8bc351262a0a40ccef8d2aa4bd`.
The original reference inputs/archive bytes remain unchanged.

## Canonical original-model comparison

Eight C1 AR corpus walks use the same physical IDs at2/4/6/8K,PP2048/chunk2048,
TG128,cache RAM0/liveOFF/SSD0,context capacity262273 and exact incremental
checkpoints. The saved selected product is the control. Order is A/B/B/A,
then B/A/A/B, four samples per mode/frontier. No slow sample is excluded and
the benchmark measurement contract remains `core-corpus-walk-v2`.

All32AR jobs preserve the128retained output IDs and original input/token/cache
accounting. Four separate MTP cold/hot functional jobs preserve128output IDs,
draft/accept work and automatic RAM full-prefix reuse. Those are compatibility
checks, not resumed MTP optimization or MTP throughput claims.

All13actual C17 host-route snapshots pass. Three separate2K/TG1 profiler jobs
show48native versus48cooperative AR calls,36SSM and12attention, with the
expected32versus64threads and unchanged output-row grids. Prefill has no
cooperative call and its complete kernel-count map is unchanged. Candidate MTP
has zero cooperative calls and retains native HC prefill. These traces are
diagnostics, not the unprofiled throughput samples in the table.

## Decode attribution closure

Both AR traces have identical non-target decode dispatch counts. The target
Q8 sum falls8.934739->8.690297ms. Across all decode kernels and gaps:

|Candidate minus control|Delta ms|
|---|---:|
|Target Q8 kernels|-0.244442|
|All other kernels|+0.016103|
|Gaps|-0.007346|
|Complete decode span|-0.235685|
|Closure residual|0|

This supports an actual Q8 contribution to the decode gain. The control's
prefill profile includes263.386ms of gaps versus14.797ms in the candidate;
that is not an unprofiled PP speedup or a newly identified cause of every
readiness tail. Actual unprofiled PP samples above remain the comparison.
No measured bandwidth or occupancy ceiling is asserted.

## Closure and remaining normal-default gate

All39original-model jobs, frozen review and launcher exit0. All126artifact
hashes, identical local CPU replay,all13host snapshots and independent external
retirement pass. Owned PID/start/groups are absent,KFD empty,model metadata
unchanged and the registry tail matches release. Original-five-FD/GLM-off
waivers apply without a held-FD claim. No remote build/install/tuning,model
hash/change,Harbor patch,foreign cleanup or future grant. MTP work stays paused.

Plan `76c0dc3dae08987fcc69d62d91d56f4253c98ef77adc9311852b08a61a1688d6`;
strong `2aa3a7ccadca763ee37d8619b6dd9d3cf5df2cb2ec06962dde3e7d214bee2a6e`;
release `e80ff54d4068cc36c19f0c2f97619388f7c76a3866a336c8544aa14a1ab55854`.

Next: enable the qualified shape/phase/device route in the normal build,
verify the same exact GPU body and shared binding, then check actual default
AR launch and MTP exclusion with diagnostic environment unset. Do not reuse
this window's admission or call a merely compiled default qualified.

[Portable qualification](../../../../../development/validation/qwen-q8-k-model-2026-10-21.json).
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r163-q8-k-model-build/`
and `r164-q8-k-model/`.
