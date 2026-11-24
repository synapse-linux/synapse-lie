<!-- SPDX-License-Identifier: MIT -->
# Current-parent resource diagnosis

R181 qualifies one specific wave/LDS counter group on the actual gfx1151 host.
The selected R165 inference binary is unchanged. This diagnostic is not a
throughput comparison, a measured DRAM ceiling, or an occupancy measurement.

## R381 routed Q2 down: real partial rows and an existing specialization

The retained R347 PP2048 metadata already includes the down map before its
appended mixed IQ2 spans. CPU reconstruction checks all 48 expert-major maps
and all counts: 512 experts, 10 used/token, 983,040 assignments. This is a real
historical workload with invalid performance timing, not current R374 branch
counters or a newly measured gain. Current Q2 down uses M2560/K640/BM128/BK2,
BN48; it costs 151.631154 ms (12.343% of current diagnostic prefill kernel time).

| Padded live rows in a BN48 descriptor | Count |
|---|---:|
| 16 | 8,077 |
| 32 | 2,047 |
| 48 | 18,832 |
| All descriptors | 28,956 |

Partial descriptors are 34.963%. The native kernel already omits 18,201 dead
16-row WMMA steps: 68,667 live versus 86,868 nominal steps. This is not a new
compute optimization. Source-level zero B publications into wholly dead
fragments total 7,455,129,600 logical bytes across this workload, from a total
35,581,132,800 B publications. Actual physical traffic and occupancy are
unmeasured; those logical bytes are not a promised latency saving.

The current module already contains the BN16 specialization: 85 VGPR,
14,464 LDS bytes, zero scratch, versus BN48's 96 VGPR/18,560 LDS/zero scratch.
Both preserve the same encoded weights and arithmetic family. Static resource
sizes alone establish neither a faster kernel nor another resident CTA.

There is a concrete metadata adapter rather than a new numerical kernel:
for the 8,077 descriptors whose padded remainder is exactly16, multiply the
old tile index by3 and keep the expert bits. A BN16 consumer then starts at
`(3 * old_index) *16 == old_index *48`. Every descriptor and all16local row
coordinates verify exactly, with no index overflow in this captured scope.
Other descriptors remain nativeBN48. The 32-row case is deferred: BN32 is not
accepted by the current C17 routed selector and is not silently assumed present.

Next qualify a private C17 partition/rebase over actual current callers,
borrowed metadata lifetime, numerical arrays and actual graph/module selection.
Price the extra launch/metadata cost against smaller static B staging. No model
route/default, GPU scope, speed/quality claim or additional weight quantization
is admitted by this CPU intake. Gather indices and actual activation/weight
payloads were not captured; a synthetic replay may match counts/offsets, not
claim their unknown original locality. MTP optimization stays paused.

R382/R383 implement and qualify the metadata/caller contract. Actual R384
full GPU qualification is bitwise exact, but the native16 partition regresses
5.825..7.524%across two synthetic slot layouts and full/prepared timing routes;
all24measured pairs lose. Even prepared graphs regress, so extra host metadata
work cannot explain the entire effect. The native48 policy stays selected;
smaller static native16 resources establish no latency or occupancy benefit.
[Complete numerical/cost/closure result](Q2-NATIVE-TAIL16-COMPONENT.md).

[Reconstruction, source binding and exact existing shader resources](../../../../../development/validation/qwen-q2-down-envelope-intake-2026-10-25.json).

## SSM A-fragment lifetime: lower register count loses

R194 changes only the private SSM loop's visit order and compiler scheduling
anchors. It retains one output-row A fragment while visiting eight token tiles,
then rereads B from LDS for the second row. Global lookahead, tile geometry,
each accumulator's K16 order, Q8 reconstruction, convolution/history, tails
and boundary kernel remain unchanged. The selected product is not modified.

| Comparison | Native | Row-serial candidate |
|---|---:|---:|
| VGPR per thread | 220 | 216 |
| LDS bytes per block | 49152 | 49152 |
| Private scratch bytes | 0 | 0 |
| Static WMMA instructions | 64 | 64 |
| Static CTA barriers | 2 | 2 |
| Static LDS vector loads, whole emitted body | 232 | 296 |
| Complete operator at2048 rows, ms/call | 4.774652 | 5.115276 |

All six measured pairs regress; aggregate latency is+7.134%. All eight timing
pairs, including the two predeclared warmups, remain in the portable record.
The three-bank graph comparison includes the projection and boundary kernel.
Eleven cases/22 full-output pairs,44 FP64 witnesses,48 timed-array comparisons,
three changed-input graph replays and19 invalid GPU binding refusals pass.
This rejects the tested register/LDS/issue-order tradeoff. It does not isolate
LDS bandwidth as its sole cause, measure occupancy, or establish a device limit.

R193 first failed before timing because the private host wrapper admitted the
deliberate8193-row invalid-binding check. The corrected C17 gate in R194 passes
eight valid shapes and21 invalid bindings, normally and under ASan/UBSan.
All GPU instructions are unchanged from R193; its failure and clean external
closure remain retained. R194 frozen/replayed review and21 hashes pass, with
20 artifacts collected locally and the raw archive retained/replayed remotely.
Strong release and external checks pass; sampled CPU/GPU maxima75.625/43 C.
[Qualification](../../../../../development/validation/qwen-ssm-row-serial-qualification-2026-10-21.json);
[failure record](../../../../../development/validation/qwen-ssm-row-serial-failure-2026-10-21.json).

## SSM internal intervals: R192 instrument qualification passes

R192 runs the unchanged R186 fixture after the R191 release. Full-output,
FP64 witness, graph-replay, timestamp and independent-review gates pass;
25 hashes verify. The large raw arrays are retained remotely and independently
CPU-replayed; the other24 artifacts are collected locally. Strong closure and
external process/group/KFD/model/registry checks pass.

| Measurement | Result |
|---|---:|
| Clock slope maximum relative difference from HIP events, six pairs | 0.443% |
| Native complete operator, three distinct banks per arm | 4.744319 ms/call |
| Instrumented complete operator | 4.842593 ms/call |
| Mean marker cost | +2.071% |
| Individual marker-cost range, all six measured pairs retained | -3.702% to +6.528% |
| Per-wave loop interval medians, measured 2K rounds | 0.151–0.157 ms |
| Per-wave epilogue interval medians, same rounds | 0.022–0.027 ms |

The predeclared instrument limits are absolute mean cost5% and individual
cost10%; these are observation-qualification bounds, not minimum gain rules.
The native/instrumented comparison includes the separate convolution boundary
kernel. Clock calibration establishes target rate consistency, not an absolute
physical-clock standard. The loop marker includes hoisted setup and the final
block barrier; the last marker precedes global-store retirement. Wave intervals
overlap and must not be summed or converted into whole-operator stall shares.

The loop is the larger observed issued-work interval. This motivates one
isolated A-fragment-lifetime comparison at unchanged BM256/BN128/BK2/eight-wave
geometry and global lookahead. One row fragment at a time can lower live
register demand but repeats B LDS reads. Machine-code evidence and measured
complete-operator cost must decide the tradeoff. The existing failed input-late
variant removed B global lookahead; this proposal retains it. No bandwidth,
occupancy, LDS-bank cause, model speedup or default change is established.
[Portable result](../../../../../development/validation/qwen-ssm-stage-qualification-2026-10-21.json).

## Idle-gap control: counter persistence fails

R191 executes the prepared R184 known-work scope on the new boot after the
owner-authorized stop of the blocking ComfyUI service. The GPU body, input
geometry, binary and installed profiler identities are unchanged from that
preparation. All four commands, independent review and launcher exit0; all60
artifact hashes,40 complete arrays and identical local replay pass.

| Synthetic pattern | Measured rep4-to-rep5 gap, ms | Raw LDS active components at rep5 | Conflict ratio at rep5 | Waves at every dispatch |
|---|---:|---:|---:|---:|
| Contiguous, uninterrupted | 0.412809 | 20 | 0% | 512 |
| Contiguous, host gap | 201.801195 | 0 | undefined (profiler emits0%) | 512 |
| Same-bank conflict, uninterrupted | 0.332537 | 20 | 96.498% | 512 |
| Same-bank conflict, host gap | 201.564975 | 0 | undefined (profiler emits0%) | 512 |

Both gap cases lose all raw LDS active/conflict counts at repetition5. The
remaining four repetitions recover their original20 active components and
ratios. Exact full-array hashes match between interrupted and uninterrupted
runs. Therefore successful computation and expected wave counts do not suffice
to qualify these LDS measurements across an idle gap. The frozen persistence
gate correctly rejects both gap cases, including the apparently harmless0%
contiguous result whose denominator is actually zero.

This single bounded control does not explain the different persistent
single-slot collapse in R183, establish a power/clock cause, or identify an
inference bottleneck. No row is discarded and no assumed correction is applied.
Next use the prepared SSM clock/full-array/complete-operator overhead fixture;
interpret its intervals only after its separate device gates pass. Otherwise
continue with fixed-operand complete-operator dependency/reuse comparisons.
The selected model build is unchanged. Independent strong/release and external
process/group/KFD/model/registry checks pass. Sampled CPU/GPU maxima80.25/39 C.
[Portable result](../../../../../development/validation/qwen-lds-gap-qualification-2026-10-21.json).

## Ordinary AR: separate current-selected cost attribution

An October21 CPU-only replay of the saved R166 trace closes the missing
short-context AR cost table. It binds to selected R165 binary SHA256
`a63415bf1d5167268c8765e973e1d39f7f278ed35263064a91a3a5971ab43777`,
the original strong receipt, and trace SHA256
`bdaebdd6957cffc6c43a5b13d8b4d07af95a1d8236fd3b446ead25ecb891a4e8`.
All 1,473 dispatches and 36 kernel names are classified. Recomputed phase
totals and every kernel call count match the original frozen reviewer.

This is one profiled AR step after physical2K/chunk2048 prefill, C1, cache off,
no MTP. The divisor is verified by 48 router calls, 48 IQ2 expert calls,
48 Q2-down calls and 36 GDN plus 12 attention calls, as well as the core's one
recorded decode call. It is not a TG128 throughput measurement.

| AR family | Dispatches | Kernel time, ms | Share of kernel time |
|---|---:|---:|---:|
| Q8 dense projections and vocabulary | 219 | 16.729838 | 50.622% |
| HC down, up/mix and combine | 290 | 6.731273 | 20.368% |
| Routed expert projections | 96 | 4.627932 | 14.004% |
| Small dense F16-compute projections | 84 | 1.802398 | 5.454% |
| GDN and SSM recurrence | 144 | 1.131168 | 3.423% |
| Attention and indexer | 96 | 0.958417 | 2.900% |
| Routing and expert epilogue | 96 | 0.392468 | 1.188% |
| Q8 activation preparation | 314 | 0.379113 | 1.147% |
| Normalization and activations | 127 | 0.236114 | 0.714% |
| PLE and history state | 5 | 0.047037 | 0.142% |
| Embedding and runtime copy | 2 | 0.012480 | 0.038% |

Kernel sum and interval union both equal33.048238ms; trace span is42.602359ms,
leaving9.554121ms without a recorded kernel and no recorded overlap. Core
decode elapsed is42.892022ms, a further0.289663ms outside that span. These
gaps include unresolved profiler/host effects. They are not a demonstrated
reactive speedup opportunity or an explanation of the slower unprofiled R166
samples. The later unprofiled R167 comparison remains separate.

Within the Q8 row, the selected K-cooperative input projections cost8.693190ms,
the ordinary vector projections5.176077ms, and vocabulary2.860571ms. The
generic non-gated vector has97 calls at the same output grid that combine
SSM output, attention output, shared-expert down and PLE value roles with
different K. Grid and name alone cannot attribute those roles' separate costs.
A subsequent source/neighborhood replay resolves those calls against the
retained exact R165 executor, preceding activation quantizers/recurrences and
host role counts. An incompatible predecessor is rejected. This is explicitly
source-derived attribution, not recorded per-launch matrix pointers.

| Q8 role | K / output rows | Calls | Kernel time, ms | Logical weight payload per step, bytes |
|---|---|---:|---:|---:|
| SSM stacked input | 2560 / 16384 | 36 | 6.834836 | 1,604,321,280 |
| Vocabulary | 2560 / 248320 | 1 | 2.860571 | 675,430,400 |
| SSM output | 6144 / 2560 | 36 | 2.665693 | 601,620,480 |
| Attention stacked input | 2560 / 13312 | 12 | 1.858354 | 434,503,680 |
| Attention output | 6144 / 2560 | 12 | 0.887738 | 200,540,160 |
| Shared gate/up, two matrices | 2560 / 640 | 48 | 0.841699 | 167,116,800 |
| Shared down | 640 / 2560 | 48 | 0.459593 | 83,558,400 |
| PLE key | 2560 / 10240 | 1 | 0.139956 | 27,852,800 |
| Indexer query | 2560 / 512 | 12 | 0.091319 | 16,711,680 |
| Indexer key | 2560 / 128 | 12 | 0.050080 | 4,177,920 |
| PLE value | 2560 / 2560 | 1 | 0.039999 | 6,963,200 |

All219 Q8 calls reconcile. The payload is3,822,796,800bytes across all327
original target/shared Q8 tensors;10 MTP-only Q8 tensors are excluded. Each
row prices one logical pass using the original34-byte/32-weight blocks and
actual stacked dimensions. It excludes repeated loads, activations, state,
other formats and cache/transaction effects. It is **not measured DRAM traffic**
or a measured bandwidth ceiling. Small-GEMM specialization type1 means prepared
F16 operands, not necessarily F16 in the original tensor table.

The trace is also a first-step diagnostic with`--warmups 0 --gen-tokens 1`.
The retained C17 graph owner executes a new shape eagerly before later capture
and replay. This source/command evidence does not establish steady replay cost.
Two gaps dominate:3.342348ms between the first shared-down and routed-input
quantizer, then2.565788ms before the first IQ2 expert kernel. Together they
account for5.908136ms; the remaining gaps total3.645985ms. The cause of those
two pauses is unproven without API/initialization evidence. Do not call them
PLE waits or a sustained reactive penalty. A subsequent bounded AR diagnosis
must distinguish first eager execution, graph capture and established replay.
All gaps and slow samples remain retained; none is excluded from accounting.

The fixed Q8 and HC costs justify keeping ordinary-AR investigation separate
from the prefill SSM matrix instrument. The additional projection budget below
prices the major remaining weight formats, but does not yet choose an
optimization: intermediate/cache/DRAM traffic, dependency cost and sustained/
long-context behavior remain unqualified. No bandwidth ceiling is inferred.
A single-step trace cannot dismiss attention at deep context or multi-row amortization.

### Prepared projection weights and existing reuse

The exact retained executor/loader, selected archive map, original tensor
catalog and source bodies unchanged since R165 close the large-projection
weight budget. Router and alpha/beta are stored F32 but prepared as F16;
HC injection is stored F16 but widened to F32. Pricing file widths alone
therefore gives the wrong runtime operand budget.

| Reached AR projection | Logical prepared weight bytes per step | Kernel time, ms |
|---|---:|---:|
| All Q8 roles above | 3,822,796,800 | 16.729838 |
| HC down, 97 calls | 635,699,200 | 2.894125 |
| HC up/mix, including 96 F32 injection branches | 651,427,840 | 3.155481 |
| Router stack, 48 calls | 126,074,880 | 1.334291 |
| SSM alpha/beta, 36 calls | 17,694,720 | 0.468107 |
| IQ2 paired expert gate/up, ten slots per layer | 405,504,000 | 2.446263 |
| Q2 expert down, ten slots per layer | 309,657,600 | 2.181669 |

This subtotal is 5,968,855,040 bytes: 5,253,693,440 fixed plus 715,161,600 routed.
The fixed share is 88.018% **of this projection-weight subtotal**, not of total
DRAM traffic or total execution time. Associated kernels account for 29.209774 ms,
88.385% of the recorded cold-step kernel sum. Weight payload is one logical
pass over prepared operands; repeated requests, caching, activations and state
are excluded. Expert payload assumes ten nonnegative slots; the trace does
not capture their actual IDs. No bandwidth ceiling follows from this arithmetic.

### Precision boundary: existing preparation is not a losslessness proof

The owner explicitly questioned F32-to-F16 narrowing on October 21. The
selected R165 loader already queues this conversion in `Uploader::Stack`
for router/shared-gate weights and SSM alpha/beta weights. At upload completion,
`NarrowActivations` produces F16 operands and the original device F32 allocation
is released. The source hashes are retained in the projection-budget record.
The recent budget commits only document this behavior; they introduce no cast.

| Operand | Original storage | Selected preparation | What this establishes |
|---|---|---|---|
| Router and shared-gate stack | F32 | F16 | CPU round-trip changes 18,965 original values; 108 become zero. |
| SSM alpha/beta stack | F32 | F16 | CPU round-trip changes 5,908 original values; 626 become zero. |
| HC down/up weights | F16 | F16 | No new weight narrowing in this preparation. |
| HC injection weights | F16 | F32 | Exact widening for finite values; unrelated to the narrowing above. |

F32 accumulation cannot recover information lost when operands are narrowed.
Conversely, a tensor stored as F32 can contain values exactly representable in
F16; the storage label alone does not prove an actual quality regression.
R187/R188 now inspect all 168 original target tensors in two bounded CPU-only
reads on `.157`, preserving file identity including access time. They read
287,539,200 payload bytes per pass, not the full 147 GB model. All 168 tensor
hashes and common conversion statistics match between passes. A bit-based
IEEE representability oracle checks every finite value independently of the
NumPy conversion; the local standard-library replay checks 580 retained cases.

Of 71,884,800 finite values, 24,873 (0.034601%) change in the CPU F32/F16/F32
round-trip, including 734 nonzero values becoming zero. The maximum absolute
error is 2.9802322387695312e-8, with no overflow. The converted arrays contain
269,778 half subnormal values; actual device conversion/consumption remains
unverified and must account for subnormal handling. A small global fraction or
absolute error does not establish harmless routing or recurrent-state behavior.
The effect on model quality is still unknown.

All 71,884,800 original words have zero low 16 bits and are **exactly
representable as BF16**. This establishes a lossless storage possibility for
these particular weights: storing their upper word and zero-extending it
recovers the original F32 bits. It does not authorize BF16 activation rounding,
BF16 arithmetic, a new matrix route or a default change. The existing scalar
BF16 reader already performs this reconstruction; the loader and full prefill/
AR consumer chains still need qualification before such storage can be selected.
Original nonzero magnitudes range from 1.1226575225009583e-12 to 3.28125.

There is a concrete dispatch hazard: the retained `Executor::Dense` selects
`LIE_QWEN_DENSE_BF16_BLASLT` from the prepared weight type and then calls
`NarrowActivations(..., true, ...)`. Simply changing the stack descriptor to
BF16 therefore changes activation precision for matrix rows as well. The F32
matrix branch takes the original F32 activations. Small non-prefill batches
of up to eight rows use the existing scalar reader and F32 activations.
Prepared storage, activation type and accumulation type need distinct contracts;
a descriptor flip cannot be called a lossless storage-only implementation.

[Original-value audit, source identities and limits](../../../../../development/validation/qwen-original-stack-precision-2026-10-21.json).

#### Owner proposal: lossless exponent grouping, measured on original values

R189 tests a concrete CPU representation for the same 168 tensors. It keeps
contiguous matrix order, stores a minimum biased exponent per block, then
integer exponent differences for each value. Sign and fraction are retained
exactly. Unlike a common-exponent arithmetic format, this does not shift away
low significant bits. For arbitrary F32 values, sign plus the full fraction
still require 24 bits; exponent grouping alone does not make the fraction
smaller. These particular tensors allow an eight-bit sign/fraction field
because all original low 16 bits have already been verified zero.

```
E_base = minimum(original_exponent in block)
delta[i] = original_exponent[i] - E_base
width = bit_length(maximum(delta))
original_bits[i] = sign_bits[i] | ((E_base + delta[i]) << 23) | fraction_bits[i]
```

All 71,884,800 words are packed into byte arrays, decoded and compared at their
original positions for each block size below: zero bit mismatches. All 168
payload hashes and original precision totals match R188. Original file identity,
including access time, is unchanged. There are 38 observed biased exponents
from 87 through 128. None of the tested contiguous blocks has a single exponent;
using just one shared exponent without differences would be incorrect here.

| Representation of these 168 tensors | Bytes, including stated metadata | Saving versus exact BF16 payload |
|---|---:|---:|
| Original F32 payload | 287,539,200 | — |
| Exact BF16 payload | 143,769,600 | baseline |
| 32-value exponent blocks, address table, 16-byte alignment | 129,557,776 | 9.885% |
| 128-value exponent blocks, address table, 16-byte alignment | 118,095,504 | 17.858% |
| 256-value exponent blocks, address table, 16-byte alignment | 113,572,608 | 21.004% |

Each packed block has two header bytes, one sign/fraction byte per value and
packed exponent differences. The addressable-layout estimate includes a uint32
offset for every block plus a sentinel, a 16-byte descriptor per tensor, and
rounds each block to 16 bytes. The underlying 256-value byte payload before
those additions is 108,514,848 bytes. Most 256-value blocks need four exponent
delta bits; 7,426 need five and one needs six. Actual GPU allocation, transaction
cost, offset loads, bit extraction, registers and matrix operand delivery are
not measured. Globally sorting by exponent was not required or implemented;
such sorting would need an index map and preservation of reduction order.

The selected loader already uses a 16-bit prepared representation. Consequently,
the relevant additional logical-byte reduction here is 30,196,992 bytes, not
the full reduction from F32 file storage. It is 0.5059% of the previously priced
major-projection weight subtotal, not a prediction of total traffic or speed.
This is a precision-preserving storage candidate for these tensors, not a
replacement for investigation of larger Q8/HC/routed costs.

Two CPU suites pass (eight cases each), including an independent scalar codec,
all 65,536 BF16 bit patterns with special values, asymmetric full F32 patterns,
tails, invalid/truncated payloads and deliberate bit corruption. Integer byte
accounting is independently replayed for all tensors. No runtime reader,
prefill/AR integration, GPU speed or task quality is qualified. Reconstructing
original weight bits must not trigger BF16/F16 activation narrowing or a change
in reduction order. The current product and original model remain untouched.
[Packing evidence and scope](../../../../../development/validation/qwen-exponent-packing-2026-10-21.json).
The [AMD BF16 format definition](https://docs.amd.com/r/en-US/68552-AOCL-api-guide/BFloat16-Format)
documents its eight exponent and seven fraction bits; exactness here follows
from the measured original words, not from that format definition alone.

Keep a separate open precision gate in the existing roadmap: qualify actual
device preparation/consumption, including range/subnormal behavior, then assess
routing, recurrent state and model outputs against an original-F32 control.
Matching two candidates that both use the already
narrowed operands cannot close that gate. Existing parent-relative numerical
receipts retain their original scope.

Further format-preserving optimization must keep operand values, accumulation
and rounding contracts explicit. Prioritize layout, reuse, delivery and
compatible fusion. No new F32-to-F16 conversion or other precision reduction
is admitted by this audit. The selected product remains unchanged pending this
assessment; no new model or task-quality test was run.

The Q2 down reader traverses all three 84-byte blocks of physical K768 per row,
although only 640 activation elements are live. The fixed launcher quantizes a
1024-wide padded input and still passes 768 to the weight reader. Zero padding
does not make its third block disappear. This is source/dispatch accounting,
not a proposal to truncate the row or change the affine correction.

Two existing mechanisms prevent mistaken optimization credit:

- The scalar HC up/mix kernel already reuses each low-rank input across four
  stream outputs. Its logical input footprint is 1280 bytes, with 3,276,800 bytes
  of repeated source value reads per call; these are not measured DRAM reads.
  The full gate plane is already absent on the selected non-witness route.
- The GDN kernel keeps each F32 state slice in registers across the call, then
  writes it back. At one row, the unique state read plus write is 226,492,416 bytes
  across 36 layers, with no intermediate rollback snapshot writes. This existing
  residency is not a new candidate.

AR and prefill materializations must also stay separate. All 96 scalar HC
boundaries represent 1,966,080 bytes for one unique block-output write plus read
per boundary. Four stream blocks can read the same value, and normalization
has other consumers. This small C1 footprint does not inherit the chunk2048
prefill volume or prove a fusion gain. Remaining activation/quantization,
KV/mask, convolution/history and PLE delivery budgets are incomplete.

The next ordinary-AR discriminator should target SSM input/output and HC
weight delivery under established replay. Preserve the separate prefill
producer/consumer investigation; do not substitute another already-present
input reuse or count a removed buffer as saved device traffic.

[Portable attribution and limits](../../../../../development/validation/qwen-selected-ar-attribution-2026-10-21.json).
The reproduction scripts (`analyze.py`, then `roles.py`, then `budgets.py`) and replay results are retained in
`evidence/q2-ar-prefill-recovery-20261019/ar-direction-audit-20261021/`.
No GPU workload, selected product change or new speed gain accompanies this audit.

## Known-work control

The probe uses 16,384 threads, 256 threads per block, wave32, and 10 repetitions
per invocation. All three LDS modes select the same machine-code body, 32 KiB
of shared storage, one publication barrier and 256 scalar LDS reads per thread.
Only the lane address stride changes. Distinct same-bank addresses are separate
from the same-address broadcast control. Every full output and both guards are
saved before checking; the CPU replay recomputes all 70 output arrays.

| Pattern | Expected waves per dispatch | Observed waves | Median LDS conflict / LDS active |
|---|---:|---:|---:|
| Contiguous words | 512 | 512 | 0% |
| Distinct words, stride 32 | 512 | 512 | 96.498054% |
| Same-address broadcast | 512 | 512 | 0% |

All 30 profiled dispatches agree with the wave expectation. The derived ratio
agrees with the sums of the raw numerator and denominator. The JSON declares
20 hardware instances for each raw metric; CSV exports their sum. Comparison
checks instance cardinality and the actual printed decimal precision. The
loaded module URI, offset and size bind to the exact locally audited code object.

This establishes a useful conflict discriminator for these controls. It does
not turn the ratio into a fraction of total kernel latency or prove that a
particular model kernel is limited by conflicts. The native dynamic loop has
one `ds_load_b32` per iteration. A first local probe with volatile generic
addressing emitted FLAT loads; its failed ISA audit remains retained.

The frozen remote reviewer exited 1 because it compared CSV aggregates with
individual JSON instances. Its failure is immutable. The corrected local
review passes on the same 80 hash-verified artifacts, without rerunning GPU
work. The shared reader rejects 24 deliberately bad output/metric/shape cases.
External owned-process, KFD, model-metadata and registry checks pass. Standing
five-FD waivers apply; no held/released-FD claim is made.

## Retained memory-counter limitation

The installed profiler launcher, SDK library, AQL library and counter YAML are
byte-identical to the October 6 calibration. That earlier known 256 MiB read
returned roughly half the expected `FETCH_SIZE`, despite complete output
checks. Its failed bandwidth calibration remains in force. No assumed factor
of two, hardware bandwidth ceiling, or repeat of the same failed experiment is
used here. `FETCH_SIZE` is not collected in the new LDS scope.

[Calibration record](../../../../../development/validation/qwen-lds-resource-calibration-2026-10-21.json).
The instrument API reference is the official
[ROCprofiler-SDK documentation](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-7.2.1/);
local installed definitions and observed exports determine this qualification.

## Actual selected model: collection complete, resource cause unqualified

R183 runs the unchanged R165 binary through the shared reactive core, with
2,048 physical prompt IDs, chunk 2,048, C1, cache off, no MTP and TG1. TG1 is
only the diagnostic scope; the canonical performance comparison remains
PP2048/TG128. The same counter group observes 312 launches across 106 shape
keys and six kernel instances. These instances account for 54.898% of summed
prefill kernel time in the retained R176 trace. That time coverage is not a
fraction of wall time, attainable savings or a new throughput measurement.

The workload, frozen reviewer and launcher exit 0. All 27 collected artifact
hashes verify. The independent CPU replay matches every frozen reviewer field;
loaded code-object spans bind to the selected binary. External retirement,
KFD, model metadata and registry checks pass. No GPU job remains from this run.
R182's earlier identity-check failure remains preserved: its masked preflight
ran, but no GPU admission or model command occurred. R183 validates the actual
CLI build identity rather than expecting the model-event schema there.

Raw-instance inspection finds a problem that aggregate CSV/JSON agreement
alone did not detect:

- The first seven selected launches have 20 nonzero LDS-active components.
- All remaining 305 launches put both raw LDS counters in the same single
  serialized component, with exactly equal values. The resulting ratio is
  always 100%. This transition affects every measured family.
- Two launches also violate the expected wave count: dispatch 2536 reports
  55,234 instead of 22,640; dispatch 2538 reports 157,120 instead of 107,200.
- The saved trace contains no overlapping recorded kernel for any of the 312
  selected launches. This does not establish that all possible interference
  was observed, or identify the instrument failure's cause.

| Kernel instance | Launches | Single identical-counter component | Resource cause qualified |
|---|---:|---:|---|
| Dense F16-compute SSM projection | 36 | 35 | No |
| Routed Q2 down | 48 | 47 | No |
| Paired IQ2, BN128 | 48 | 47 | No |
| GDN row split | 36 | 35 | No |
| HC-down fused epilogue | 96 | 94 | No |
| Paired IQ2, BN64 | 48 | 47 | No |

The frozen `LDS_counter_valid` fields test wave counts and ratio arithmetic;
they do not test this distribution collapse. Preserve them as recorded, but
the later independent assessment marks resource interpretation **unqualified
for all six instances**. Do not report their aggregate ratios as bank-conflict
cost, and do not select only the first seven rows to claim a model bottleneck.
R181's scalar known-work control remains valid within its own scope. It does
not qualify every vector LDS access or this model collection route.

[Model assessment and exact receipts](../../../../../development/validation/qwen-model-resource-assessment-2026-10-21.json).
The full instance audit and CPU replay are retained under
`evidence/q2-ar-prefill-recovery-20261019/r183-model-resource/`.

## Consequence for the next optimization

The current trace still ranks routed/preparation, dense projection and HC as
the largest prefill families, together about 81.6%. Their resource limit is
still open. First investigate the counter transition on the saved trace and
choose a bounded discriminator before requesting another device measurement.
If counters remain unreliable, use a controlled dependency/reuse comparison
with fixed operands and complete producer/consumer timing. Do not substitute
another undirected tile/prefetch sweep or an assumed DRAM ceiling.

The broader P01–P07 mechanisms, ordinary decode diagnosis, host-readiness
tails and current-composition 256K/C1–C8/HTTP/task-quality gates remain open
in the existing roadmap. R179's small HC barrier experiment stays deferred.
MTP optimization stays paused. No inference algorithm, selected kernel or
performance default changes in this diagnostic delivery.

## Bounded persistence control prepared; device execution pending

Inspection of the R183 trace places a 141.072802ms GPU idle interval before
the first selected dispatch with the collapsed counter distribution. The last
preceding recorded kernel is dispatch1779, the next kernel is1780 and the first
bad selected record is1793. This is a temporal association, not proof of a
power-state or profiler cause. No power, clock or driver setting is changed.

R184 adds only an optional 200ms host pause before repetition5 of the existing
known-work probe. Four invocations compare contiguous and distinct same-bank
patterns, each without and with the pause. The independent reviewer checks
every ratio, wave count, raw-instance distribution, actual dispatch interval
and all40 complete output arrays with guards. A successful collection is
separate from successful counter-persistence qualification.

The HIP unique compilation symbol changes the ELF hash. Exact `.text`, kernel
descriptors and metadata remain identical to R181; both original modules and
the overly strict initial whole-module assertion failure are retained. A
subsequent local audit-helper error is also retained. Corrected local checks
pass, including10 persistence rejection controls, the existing24 reader
controls and13 frozen-plan/stage rejection cases. The local build uses no GPU.

Plan `2f84a3186f9e469337e079ef180edfbed30ddc86530cbac6c7ecd747f8bac422`
is frozen, but SSH exits255 with `No route to host` before any stage or GPU
command. One read-only connection retry fails the same way. The earlier
successful read-only registry check observed R183's release; machine
availability after the connection failure is unknown. No performance or
counter-persistence result is claimed.

[Preparation and preserved failures](../../../../../development/validation/qwen-lds-gap-preparation-2026-10-21.json).
This is one bounded discriminator. Persistent instrument failure redirects
the work to complete-operator comparisons with fixed operands; it must not
create an indefinite profiler-repair prerequisite for the remaining kernels.

## R185 — local SSM stage instrumentation, not a measured optimization

The native Q8/F16 SSM projection contributes 149.279 ms, or 12.0475% of
R176's prefill kernel sum. Its shared body contains Q8 reconstruction, operand
staging, WMMA, transposition and the convolution/store epilogue. The separate
boundary kernel remains part of the complete-operator comparison. The retained
whole-kernel measurement does not say which internal interval dominates.

The private diagnostic reuses that exact body and the existing full-array,
FP64, tail, changed-input graph and timing harness. Three wall-clock samples
per wave delimit setup/fetch/matrix/barrier work and the epilogue through
store issue. There are 8,192 wave triplets at 2,048 rows. All samples, guards
and inactive tails are retained. Concurrent wave durations are not additive
kernel latency; timestamp 2 does not establish global-store completion.

`wall_clock64()` lowers to `MSG_RTN_GET_REALTIME` in the actual gfx1151 object.
The fixture reads the runtime rate in kHz. The official HIP timer contract
distinguishes this API from the unreliable GFX11 `clock64()` path:
[HIP timer functions](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.1/how-to/hip_cpp_language_extensions.html#timer-functions).
API documentation and an event-envelope check do not replace independent
clock calibration on the target.

Local audit retains all 22 selected parent GPU bodies and metadata plus nine
public host entries exactly. One private probe is added. Native/probe counts:
64 WMMA instructions, 232 LDS vector reads and two static CTA barriers each;
VGPR 220/222, SGPR 19/25, LDS 49,152 bytes and no reported spills. The probe
adds 56 static instructions and three compiler-generated store waits. Its
perturbation must be measured against the uninstrumented complete operator.
Unchanged instruction counts do not prove numerical equivalence or occupancy.

Local CPU file-ownership checks pass normally and with ASan/UBSan/leak
detection. Timestamp/schema controls reject poisoned, reordered, incomplete,
overflowing-event and wrong-rate records. The original full-array checker is
shared rather than replaced by timestamp validity. Peak CPU is 84.625 C.
The initial template assertion and ambiguous-symbol audit failures are retained
alongside their corrected checks.

No GPU execution or model selection occurred. No R185 window is frozen.
Independent timer calibration, full numerical qualification and instrumentation
overhead remain open. R184 remains a separately bounded profiler-persistence
question. Neither prepared instrument closes the dominant-family diagnosis.
[R185 build record](../../../../../development/validation/qwen-ssm-stage-preparation-2026-10-21.json).

### R186 — clock and perturbation qualification gates

The v2 private fixture adds a separate wave of unsigned integer recurrence at
65,536 and 1,048,576 iterations. Eight alternating pairs retain all 32 lane
checksums and timestamp pairs, plus guards, HIP events and a host steady-clock
envelope. Two warmup pairs remain in the evidence and receive all data checks.
The independent CPU oracle uses affine composition, not the iterative GPU loop.
Six invalid pointer/span/iteration bindings must refuse without writing output.

Six long-minus-short event differences are compared with the corresponding
device-timestamp differences using the runtime kHz rate. Every measured pair
must agree within 10%. This tests timer-rate consistency against HIP events;
it is not a claim about absolute physical-clock accuracy. Complete-operator
marker perturbation has separate bounds: absolute aggregate delta at most 5%,
every pair at most 10%. These are instrument qualification limits fixed before
the GPU result, not minimum optimization-gain thresholds. Full-array numerical
checks remain mandatory. A valid collection can retain an unqualified clock or
perturbation result; such intervals cannot guide selection.

The original numerical bodies and the R185 marker body remain byte-identical.
The added calibration body has two real-time reads around a bounded serial
integer loop. Local builds, reader rejection controls and CPU ownership tests
with ASan/UBSan/leak detection pass. A new SSH check still fails before stage;
the target clock, marker overhead and all device outputs remain unmeasured.
[R186 preparation](../../../../../development/validation/qwen-ssm-clock-preparation-2026-10-21.json).

### R385 parallel output owners remain a measured hypothesis

The next distinct Q8 decode instance gives two native waves to each row in
one four-wave CTA. Its two independent reducers replace the earlier private
sequential two-row reducer. The current native parent remains the same.
Shared scale publication saves logical requests, but input-code reads repeat
for both rows; no physical bandwidth or occupancy benefit is assumed.
The actual compiled entry uses35VGPR/10SGPR/3840LDS/zero scratch and214packets,
versus native36/11/2560/zero and175packets for one row. All96native bodies/
ABI/resources remain exact. CPU coordinate/span/graph/reviewer gates pass.

[Preparation and exact remaining GPU gates](Q8-K-PARALLEL-PAIRS-PREPARATION.md).
This adds no weight conversion, activation narrowing or normal-model default.
The original F32-to-F16 precision boundary above remains unresolved. Actual
complete operator output/timing/module checks are required before admission;
no result is inferred from register count or historical sequential timings.

R386 now completes that [GPU comparison](Q8-K-PARALLEL-PAIRS-COMPONENT.md):
all103full bitwise pairs/76encoded FP64 witnesses/168timed arrays and actual
64-vs128thread graph/module gates pass. Both shapes lose1.477/1.939%latency,
all24pairs and both order strata. Sharing scale publication and reducing
register count did not produce a speedup here; no single hardware cause is
established. Keep native, no unchanged retry/model test. Frozen CPU replay,
all28hashes and independent external release pass. Existing original-precision
and broader dominant-prefill gates remain open.

### R387 paired IQ2 feature-width preparation

Current recovered gate/up sums134.282113mswide plus82.513424mstail,17.6471%
of prefill kernel time. The R349real-count negative replay is already complete;
its stale checklist leaf is corrected, while unknown original gather/cache/
allocation context remains open. No unchanged four-wave retry is prepared.
The distinct eight-wave128-feature candidate halves source activation requests
per128outputs but raises per-CTA VGPR/LDS; BN64uses159/26752,BN128232/34944,
both zero scratch. Original table bytes and numerical expressions stay.
[Preparation](IQ2-FEATURE-WIDE-PREPARATION.md) passes CPU/static gates only;
actual complete GPU arrays/FP64/graphs/modules and mixed-route timing remain
pending. Normal model defaults and original-precision debt are unchanged.
