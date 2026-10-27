<!-- SPDX-License-Identifier: MIT -->
# Current HC normalized-view parallel publication — R435 preparation

One private prefill candidate now reaches the representation actually used by
the selected R420 numerical module. It changes only how the two HC up/mix K16
accumulators publish through LDS. No model selector or normal default changes;
R421 PP/AR measurements remain the performance reference and MTP stays paused.

## Actual cost, caller and historical evidence

R432 reattributes the exact selected R420/R421 traces. In the final 2048-token
chunk at 8K, all HC stages total 307.936984 ms/23.4186% of kernel duration.
The current `HcQ8NormViewMix` owns 48 calls/44.2136 ms. It consumes original
F16 up weights, the existing F16 low-rank result, F32 residual/gamma/scales,
then publishes mixed F32, existing RN-F16 and tiled-Q8 outputs. It is a subset
of that HC cost, not a proposed remedy for all HC or all prefill time.

The retained shared caller is `Executor::HcMixPrepared` ->
`lie_hip_qwen_hc_q8_norm_view_mix`. Its old parallel branch explicitly requires
`!use_q8_view`; enabling that old diagnostic does not cover the 48 current
view calls. R204 qualified materialized-F32/deferred-F32 operators at
-1.717%/-1.470% latency. R207's model result was mixed under the older slow
PLE reader. Those results remain valid in their scopes; neither qualifies or
rejects this current normalized-view adaptation.

The current ordinary-prefill shape is rows2048, M10240, K320, hidden2560,
four streams; BM256/BN128/BK1, 512 threads/wave32, 640 CTAs. Useful work is
6,710,886,400 FMAs per operator. Source-request bytes are explicitly priced:

| Original operand | Requested bytes | Unique logical bytes |
|---|---:|---:|
| F16 up weights |104857600|6553600|
| F16 low-rank input |52428800|1310720|
| F32 residual |83886080|83886080|
| F32 gamma |83886080|40960|
| F32 per-stream scales |20971520|32768|
| Total reads |346030080|91824128|

Mixed F32/F16/Q8 writes total 37,355,520 bytes. Both arms have the same
requests, mathematical work and original storage. These are logical/source
counts, not physical DRAM transactions or a bandwidth ceiling. Cache reuse,
achieved bandwidth and occupancy remain unmeasured.

## One cooperation axis

The native epilogue publishes low, synchronizes, adds high through the same
LDS plane, synchronizes, consumes, then retires readers. The candidate publishes
both disjoint chain planes before one barrier. Consumers execute the same rounded
low+high addition, sigmoid, ordered FMA and publication. A second barrier retires
all readers before either chain reuses its plane. Eight dynamic epilogue barriers
per CTA are removed, 5120 per full operator; K-stage barriers stay unchanged.

`NormViewLoad4` remains the existing selected helper. Both original F32 multiply
roundings are anchored before mixing; the omitted materialized F32 row is never
read or recreated. No quantization, reduction-order change, new precision
conversion, allocation or CPU forward is introduced. Producer/down/injection,
the shared half-arena alias and one-use C17 ticket remain unchanged.

The private `LIE_QWEN_HC_VIEW_PARALLEL_DIAGNOSTIC` capability compiles
`HcQ8NormViewParallelKernel` and its borrowed-span entry. It is not connected to
normal bench/server dispatch. The entry reuses the original C17 span validator
and grid plan, passes the same nine arguments, and propagates enqueue failure
without retry. Unsupported rows/spans refuse before enqueue.

## Compiled evidence and CPU checks

All 23 selected F16-projection GPU functions retain exact instruction extents
and complete argument/resource metadata in both the normal rebuild and the
combined private object. The latter adds exactly one numerical function.
Full disassembly-byte coverage passes for both reached functions.

| Static property | Selected parent | Private candidate |
|---|---:|---:|
| Instruction packets |3701|3171|
| Static barriers |28|20|
| Static WMMA instructions |32|32|
| VGPR / SGPR |256 / 25|252 / 25|
| LDS bytes |24576|33280|
| Private bytes / register spills |0 / 0|0 / 0|
| Kernarg bytes |328|328|

The current fixed-K compiler partially unrolls the K loop; old R204's 26/18
static counts do not apply. Dynamic source counts are 44/36 barriers per CTA.
Larger LDS is a real cost. Lower static packets/registers are not a speed claim.

Eight focused CTests pass, including ASan/UBSan/LeakSanitizer. Per mode:
1954 actual private-entry row geometries/nine arguments/grid/stream, 309
pre-enqueue refusals and sticky launch error; 262144 independent chain
publications, 131072 delayed-add reads, 693200 grouped-grid/tail checks and 32
wrong-plane controls; existing C17 ownership/alias/one-use tests; and 5862
captured-ABI CPU node checks with 90 refusals. These are CPU contracts, not
GPU numerical qualification or model inference.

Preserved failures: the initial non-template wrapper caused discarded-branch
static assertions; retaining the parent's constrained template form fixes the
compile without numerical-body changes. Sandbox CTest exited8 because LSan
cannot initialize under ptrace; unchanged tests pass outside that sandbox.
The first static checker incorrectly expected historical barrier counts and
exited1; exact current-function disassembly corrects that expectation. No gate
is replaced by a skipped check. Local GPU visibility stays masked, nice10,
at most two build jobs, peak80.125C under the 98C local operating limit.

## Remaining acceptance

Bind the complete current producer/down/up chain with identical selected
producer/down functions in both arms, distinct native/private mixers, actual
model aliases, full guarded arrays and asymmetric/zero/subnormal/tail cases.
Require changed-input graph replays, all argument values/dependencies and
complete loaded-module identity. An independent saved-array reader must reject
corruption. Measure balanced steady complete-operator timing, including equal
per-arm conditioning, retaining every warm/slow sample and order stratum.
Only a qualified benefit proceeds to shared-model integration and matched
PP2048/TG128 corpus walks with separate ordinary-AR guards.

No GPU run, numerical launch, throughput gain, model quality, default delivery
or broad P05 completion is claimed here. Last verified GPU release remains
R434. The 2300 PP/37 AR objective remains open.

[Machine-readable preparation receipt](../../../../../development/validation/qwen-hc-view-parallel-preparation-2026-10-27.json).
[Current selected-artifact costs](ATTENTION-NATIVE-TILE-WORK-R432.md).
[Historical parallel-publication scope](HC-MIX-PARALLEL.md).
