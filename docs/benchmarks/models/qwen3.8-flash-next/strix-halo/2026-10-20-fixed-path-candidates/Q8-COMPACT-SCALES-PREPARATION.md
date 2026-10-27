<!-- SPDX-License-Identifier: MIT -->
# Original-half Q8 scale transport — R437 private preparation

One private ordinary-AR candidate removes duplicated scale publication inside
the selected two-wave Q8 input operator. It preserves original Q8_0 weights,
Q8_1 activation bits, rounded products, ten-step lane FMA sequence and native
32-lane butterfly. This is lossless transport of an already-half scale; it is
not a new model/activation quantization or F32-to-F16 weight conversion.
Normal R420/R421 throughput remains selected, and MTP stays paused.

## Actual selected cost and shape

R432's exact selected R420/R421 saved trace reaches this operator36times at
M16384/K2560 and12times atM13312/K2560 per diagnostic decode step. At8K they
total8.779094ms/25.8237% of kernel duration; all Q8 dense is14.119520ms/41.5325%.
The caller is `Executor::Dense(Q8Input)` ->
`lie_hip_qwen_q8_vector_k_cooperative`, guarded by the shared C17 ordinary,
singleton, non-prefill shape policy. Prefill, MTP and other shapes remain native.

Original stored Q8_0 bytes per operator areM*(2560/32)*34:
44,564,480 atM16384 and36,208,640 atM13312. Weighted by36/12actual calls they
are2,038,824,960logical weight bytes per diagnostic step. The unique Q8_1
input remains80*36=2880bytes per call. The retained tensor catalog and current
C17 guards agree with the actual shapes; no model payload or fresh model-header
read is performed for this intake.

That logical byte/time rate is close to the same trace's large contiguous
vocabulary read proxy. Neither establishes physical DRAM bytes, saturation,
an architectural ceiling or sustained AR throughput. The single cold
diagnostic step is not substituted for the canonical TG128 measurement.

## One typed cooperation axis

Each original K32 input scale is consumed by four K8 lanes. The parent widens
and publishes four identical F32 values in`scales[10][32]`. The candidate
keeps`scales[10][8]` as the original half bits, with only the first of those
four lanes writing. Wave zero loads the same scale per group and widens it
exactly, anchoring the F32 value before the unchanged FMA. Both producer waves
still publish every original rounded product and reach the same CTA barrier.
There is one output row and two waves per CTA, with no new reducer, mirror,
global tensor pass, allocation or model selector.

| Logical LDS bytes per output row | Native | Private |
|---|---:|---:|
| Product writes |1280|1280|
| Scale writes |1280|160|
| Product read requests |1280|1280|
| Scale lane read requests |1280|640|
| Total requests |5120|3360|
| Allocation |2560|1440|

All original global weight/input requests stay unchanged. These LDS source
counts are not physical transactions or a performance prediction. Unique-writer
predication, halfword bank access and consumer conversion can offset the saved
requests. R366 planar mirrors, R377 sequential output pairs and R386 parallel
output pairs remain negative/mixed in their exact tested scopes. This candidate
keeps the current one-row ownership and tests only scale representation and
deduplication; it does not repeat those output-owner/layout algorithms.

## Actual source, ISA and CPU qualification

The shared`q8_k_cooperative_body.inc` retains its old body unless the new private
scale capability is explicitly bound. A component-only probe instantiates
`mul_mat_vec_q8_k_compact_scales` with the same three numerical arguments.
Normal bench/server sources never include its private entry. Borrowed-span
extent/alignment/alias checks reuse the existing validated C17 shape owner;
both native and candidate keep the M-by1/block64 launch. Errors propagate
without retry or consumer publication.

The normal rebuild and private combined object retain all96selected vector
functions' exact instruction extents and full ABI/resource metadata. Exactly
one numerical function is added; full disassembly-byte coverage passes.

| Static property | Selected parent | Private |
|---|---:|---:|
| Instruction packets |175|218|
| VGPR / SGPR |36 / 11|34 / 11|
| LDS bytes |2560|1440|
| Private bytes / spills |0 / 0|0 / 0|
| Barriers |1|1|
| Kernarg bytes |24|24|
| Threads / wave |64 / 32|64 / 32|

The instruction increase is retained, not hidden behind the LDS/register
reduction. Static legality and allocation do not prove occupancy or speed.
Six focused CTests pass in normal and ASan/UBSan/LeakSanitizer modes. An
independent CPU address/bit oracle checks all65536half patterns at every K32
block:20,971,520scale reads and5,242,880unique writes per mode. This proves
bit transport, not a GPU numerical forward or a NaN numerical contract.
The actual private HIP entry is compiled under a CPU recorder and checks
both shape grids, three exact pointers/stream,40pre-enqueue refusals and
sticky launch-error return. Original vector policy tests also pass.

The initial sandbox CTest exit8/LSan ptrace startup error remains; unchanged
tests pass outside the sandbox with leak detection enabled. An initial search
used an absent glob before resolving the real vector source; it is retained
without an absence/runtime conclusion. Local GPU visibility stays masked,
nice10/max two jobs, peak80.25C under98C. No GPU workload is run here.

## Remaining acceptance

Build the complete operator qualifier with the exact current native/private
module. Require full guarded outputs, original encoded operands and independent
FP64 witnesses, zero/subnormal/asymmetric cases, changed-input graphs with all
pointer values/dependencies, complete loaded-module identity, and a reader that
rejects corrupt output/archives. Then compare both reached shapes with identical
three-bank graph timing and equal per-arm conditioning, preserving warm/slow
samples and order strata. Only a qualified positive shape proceeds to the shared
model caller and PP2048/TG128 corpus-walk/AR confirmation before normal admission.

The candidate is implemented/CPU/static verified, not GPU numerically qualified,
model-selected or measured faster. Last actual release remains R436. Broader
Q8/HC, original precision/task quality, serving and2300PP/37AR remain open.

[Preparation receipt](../../../../../development/validation/qwen-q8-compact-scales-preparation-2026-10-27.json).
[Current selected costs](ATTENTION-NATIVE-TILE-WORK-R432.md).
