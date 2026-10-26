<!-- SPDX-License-Identifier: MIT -->
# Current short/late-context kernel-cost intake

This is a CPU-only analysis of hash-verified R396diagnostic traces. It starts
no model/GPU job. The actual256Kmodel command exited0, but R396qualification
remains failed because of the preserved geometry checker limit160. A separate
source-derived315-bound postmortem validates its trace. R397requalification is
a separate window; none of its pending throughput is represented here.

Every observed PP/decode dispatch is classified; kernel-duration sums and call
counts reconcile. The four completed short-case profile span/union/gap totals
also match their frozen receipts. Prefix256K contains128sequential2048chunks;
a chunk here is not a TG128 corpus-walk performance sample. Whole-prefix
inter-chunk gaps are not attributed to individual chunk interiors.

## Prefill cost changes with context

| Physical context | HC ms | Q8 SSM ms | IQ2 gate/up ms | Q2 down ms | Attention/indexer ms | All kernels ms |
|---:|---:|---:|---:|---:|---:|---:|
|2048|308.158|153.776|211.382|149.646|44.056|1219.041|
|8192|307.900|153.100|213.272|150.451|150.895|1329.939|
|32768|309.546|157.058|214.771|143.180|224.117|1406.270|
|65536|312.013|157.613|214.570|142.850|264.531|1449.282|
|131072|313.010|158.782|215.547|143.378|339.579|1529.557|
|196608|310.264|158.720|216.087|143.954|394.529|1583.647|
|262144|315.063|166.835|227.670|149.372|475.356|1710.147|

At2K, HCowns25.28%of kernel time and Q8SSM12.61%. At256K, attention/
indexer owns27.80%, HC18.42%and Q8SSM9.76%. The currently tested lateBN128
IQ2 target is8.49%at256K; native64tail adds4.82%. These are diagnostic cost
shares, not projected gains, achieved occupancy, bandwidth ceilings or causal
explanations of unprofiled latency. F16compute is not proof of F16stored weights.

The last256Kchunk separates attention/indexer into12residual-WMMA calls
(233.567ms),48F32query score calls(160.714ms),48exact mask/rank calls
(80.735ms), and small pool/rope/state work. Native scoring and mark output
semantics retain non-negative score ordering and lowest-index ties. Do not
narrow F32queries or replace the arithmetic tree as an unmeasured shortcut.

## Ordinary AR remains a separate target

One actual decode step is independently identified by48router and48Q2down
calls over48layers. At2K, Q8dense owns41.57%(14.130ms), HC20.71%(7.042ms).
At256K, Q8dense is38.01%(14.167ms), HC18.92%(7.052ms), attention/indexer
10.88%(4.055ms). Kernel sum/span are33.994/43.034ms at2K and37.277/56.659ms
at256K. Instrumented first-step gaps are not steady TG128host scheduling costs
or a causal decode gain. The four prefill matrix families below now have a
logical stored-weight budget. Physical traffic, the remaining families and a
hardware ceiling remain unpriced; no throughput is derived from these times.

## Original stored formats and logical matrix work

The retained original tensor catalog is independently hash-checked against its
saved verification record. Current C17 storage/shape guards and actual R396
launch counts are cross-checked against it. This is a historical metadata
catalog, not a fresh read or hash of the current model file. No model payload
is read and no GPU work is started by this analysis.

| Prefill family | Original storage | Tensors | Calls per 2048-token chunk | Unique stored weight bytes | GEMM-only useful FMAs | Observed kernel ms |
|---|---|---:|---:|---:|---:|---:|
| HC down | F16 | 96 | 96 | 629,145,600 | 644,245,094,400 | 87.242 |
| HC up/mix | F16 | 96 | 96 | 629,145,600 | 644,245,094,400 | 86.255 |
| SSM input QKV/gate | Q8_0 | 72 | 36 | 1,604,321,280 | 3,092,376,453,120 | 153.776 |
| Attention input QKV | Q8_0 | 36 | 12 | 434,503,680 | 837,518,622,720 | 47.398 |

HC down has stored dimensions `[10240,320]`; HC up has `[320,10240]`.
Their F16 format is checked in the original descriptors and the current HC
binding. The name `HcQ8NormViewMix` describes its activation/view publication;
it does not make these HC weights Q8. The remaining 134.662 ms of the HC family
belongs to combine, normalization and preparation, not those two matrix rows.

Each of the 36 SSM stacks combines `[2560,10240]` and `[2560,6144]`, giving
M=16384, K=2560. Each of the 12 attention stacks combines `[2560,12288]` with
two `[2560,512]` tensors, giving M=13312, K=2560. The current loader copies
their original Q8_0 code/scale rows without requantization. Q8_0 storage is
34 bytes per 32 weights; F16 is two bytes per value. Useful matrix FMAs are
`sum(original matrix elements) * 2048`; convolution and fused epilogue work are
excluded from that count.

Unique stored bytes are not requested load bytes or physical DRAM traffic.
Prefill reuses weights over token tiles; cache reuse, activation conversion,
epilogues and transactions need separate accounting. These prices establish
the actual formats and sizes, not achieved bandwidth or a performance ceiling.

### Current Q8 specialization audit, 26 October

The complete current `f16_projection` code object is byte-identical in the
retained R396 diagnostic executable and the R406 normal candidate. CPU-only
inspection covers every declared function byte in its 23 kernels and five
families. This is static embedding evidence; these two families do not have a
separate post-load module capture in this intake. The old diagnostic timings
retain their original failed geometry-qualification status.

| Reached prefill operator | Static instruction packets | VGPR / SGPR | LDS bytes | Private scratch | M/K read from kernel arguments |
|---|---:|---:|---:|---:|---|
| Q8 SSM input/convolution | 3,877 | 220 / 19 | 49,152 | 0 | No |
| Q8 attention QKV/norm/RoPE | 14,872 | 221 / 39 | 49,152 | 0 | Yes |

Both entries use 256 threads, wave32 and a 160-byte argument segment. That
common ABI does not prove equal runtime generality: the SSM machine code reads
the token count but does not load the M/K argument slots. Its shared body
already makes M16384/K2560 constant and removes proven row/K predicates.
Repeating that fixed-dimension change is not a new optimization. Token-tail
handling remains dynamic and necessary.

Attention's C17 plan and actual caller already require M13312/K2560, but its
shared numerical body still reads these dimensions from the argument block.
Propagating those two constants is a distinct, unbuilt later hypothesis. It
must retain the original Q8 reconstruction, K-order, normalization, RoPE,
publication and token tails. The 14,872 static packets include its fused
epilogue and return branches; they are not executed-instruction counts or a
prediction of the benefit from specializing M/K. The unchanged original
weight budget is 434,503,680 bytes per model pass, not measured DRAM traffic.

The first extraction correctly failed because the disassembler included one
four-byte zero word beyond a function's ELF extent. Explicit ELF start/stop
addresses fix the invocation; the byte-coverage reader remains unchanged and
checks all return blocks. The corrected audit exits 0, CPU peak 87.875 C, with
all 148 R407 pinned source entries unchanged. No compilation or GPU work occurs.
The next GPU action remains the already prepared HC fixed-width gate after
R407 closure. No new numerical path, default, precision change, performance
gain or bandwidth ceiling is established by this source/ISA audit.

[Current object identities, argument-load proof and full audit receipt](../../../../../development/validation/qwen-current-q8-specialization-2026-10-26.json).

### HC-down wider-token hypothesis, not an admitted variant

At M=320, K=10240 and 2048 tokens, the current 64-feature/32-token, BK256,
one-buffer tile requests 629,145,600 operand-vector bytes per operator from
the source load loops. A 64-feature/64-token, BK128, one-buffer tile would
request 419,430,400 bytes: one third fewer requested bytes. Unique weights and
inputs stay unchanged. This is neither a DRAM saving nor a measured speedup.

| Source-derived property | Native 64x32/BK256 | Matched 64x32/BK128 control | Proposed 64x64/BK128 |
|---|---:|---:|---:|
| CTAs per operator | 320 | 320 | 160 |
| K stages per CTA | 40 | 80 | 80 |
| Barriers per CTA | 81 | 161 | 161 |
| Total CTA barrier instances | 25,920 | 51,520 | 25,760 |
| Source static LDS bytes | 50,688 | 26,112 | 34,816 |
| F32 accumulator values per thread, per chain | 8 | 8 | 16 |

All three keep 256 threads/eight waves. Larger accumulator state can raise
register use or spills; fewer CTAs can reduce latency hiding. Source LDS and
barrier counts establish neither occupancy nor synchronization latency. Actual
ISA/resources, complete outputs and full-operator timing are still required.

The retained [32x64/BK256 trial](HC-DOWN-BALANCED-TILE.md) was 9.576% slower;
the [64x32/BK128 trial](HC-DOWN-STAGE128.md) was 22.279% slower, each with zero
favorable pairs out of twelve. The wider proposal is distinct from both, but
BK128 alone is already negative evidence. Any future comparison needs the
actual native operator and a matched BK128 control, not a comparison only
against the slower intermediate variant.

No candidate was built, selected or admitted in this intake. R397/R399 have
since completed; [R404](HC-DOWN-WIDE-TOKEN-PREPARATION.md) now prepares the
private candidate and both controls, without GPU admission or normal selection.
The HC variant retains original F16 operands, both ordered K16/F32 chains,
F32 rounding before SiLU and half publication, masks/tails and sticky failures.
Compile/ISA checks, asymmetric full F32/F16 arrays, FP64 witnesses, changed-input
graphs, guards and deliberately wrong-output refusals precede operator timing.

No further precision reduction is proposed. The pre-existing loader F32-to-F16
conversion of router/SSM alpha/beta weights remains a separate open debt:
the [original-value CPU audit](../../../../../development/validation/qwen-original-stack-precision-2026-10-21.json)
finds 24,873 changed values, including 734 becoming zero, among 71,884,800.
Device conversion and task-quality impact remain unqualified. Exact parity
with that parent does not establish original-value fidelity. BF16 represents
all audited weights exactly, but a BF16 activation/arithmetic path has not been
qualified by that storage result.

[Logical pricing, source hashes and unbuilt hypothesis record](../../../../../development/validation/qwen-current-fixed-path-pricing-2026-10-26.json).

## Retained positive indexer work still needs normal delivery

The earlier [R299float-carry result](INDEXER-CARRY-MODEL256K.md) retains a
roughly8–9ms selected-kernel saving but mixed full-model pairs and a historical
slow-reader baseline. Its positive component is not discarded. Current
`cmake/provider/Source.cmake` applies its host binding only under explicit
`LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC`; the runtime builder likewise adds
the numerical object only for that private option. The current R395/R396trace
selects native`SelectScoreKernel`, not`IndexerQueryFloatCarryScore`. The
experiment was not deleted; automatic normal delivery was never closed.
That is an existing integration/qualification gap, not proof of a removed fix.

After the current late-IQ2curve, recheck the retained exact carry against the
current original-row reader and shared C17shape/phase/client route before
proposing another scalar score variant. Preserve originalF32queries, parent
bits/rank/masks/ties, native decode/MTP/fallback and exact module provenance.
Keep accepted small gains if supported; old840t/s timings are not the current
baseline. Late mask/rank and residual-WMMA remain individually measured work
items; a score-only result does not close them. At short context the larger
HC/Q8SSM rows remain large measured cost items. These duration rows identify
contracts to inspect; byte/instruction pricing is required before selecting a
new variant or claiming a bandwidth limit. No new code/default/lease or
admission follows this intake. MTPoptimization remains paused.

[All selected role/cell statistics](CURRENT-LATE-STAGE-INTAKE.csv);
[all selected kernels, counts and p95](CURRENT-LATE-KERNEL-INTAKE.csv);
[hash/source/phase coverage record](../../../../../development/validation/qwen-current-late-stage-intake-2026-10-26.json).
