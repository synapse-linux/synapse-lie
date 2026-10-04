# Original QMM dispatch and native decode recovery

The native C17 QMM plan now preserves the original PLE projection reduction
order. Its preceding target 192 heuristic selected split-K 2/8 for key/value;
the recorded complete original uses target 160 and selects1/4. The output
projection `(2560,6144)` retains the original explicit split-K 8 override.
HC down/inject keeps its existing explicit 32-slice path. Numerical kernels,
prefill arithmetic, public layouts and shared reactive ownership are unchanged.

The corrected position161 GPU comparison matches all 1,534 captured fields,
including the six original key/value weight planes, all 17 PLE observations,
all 48 MoEs/writebacks, all 36 DeltaNet replay inputs and all 248,320 BF16 logits.
Every one of873 observed second-linear-layer frontier fields across 97 decode
steps matches. These observations close the preceding localized drift; they
do not assert that every persistent state of every layer has been inspected.
Full generated sequences and timings are separate acceptance gates.

## Locate the initiating difference

The prior position112 capture is exact. A complete trace of positions65..161
then locates the first changed GDN1 projection at 119. At that position the
committed incoming recurrent state and convolution history still match; the
changed state begins at 120. This rules out attributing that first difference
to unequal incoming GDN state alone.

At119, embeddings, HC000/001, GDN0 and all first-MoE/router/writeback fields
match. PLE input has 10,240/10,240 exact values; its output has 10,239/10,240,
maximum 1.52587890625e-5. Expanded PLE observations show exact gathered rows,
scales/biases, all three norms, convolution weights, embedding and group sums.
Key output matches; value has 2 changed values among 2,560, maximum
3.0517578125e-5. The preceding PLE tail already contains 4 changed
BF16 values among 92,160 values. The corrected comparison also verifies
both packed projection matrices against freshly observed original GPU planes.

| Projection | Shape `(N,K)` | Previous native slices | Original and corrected slices |
|---|---|---:|---:|
|PLE key|10240,2560|2|1|
|PLE value|2560,2560|8|4|
|GDN/attention output|2560,6144|8|8|
|HC down/inject|324,10240|32 explicit|32 explicit|

The policy is shape based, independent of row count. Golden CPU contracts cover
rows 1/16/32/64/129, seven original graph shapes and the separate prefill plan.
Ordinary decode still caps hardware clusters at 8; HC32 uses separate explicit
partials. This is the current graph's qualified policy, not proof of complete
original split-K behavior for arbitrary future shapes requesting16/32 slices.

## Complete resident AR control at 64 prompt tokens

The corrected uninstrumented bench completes six resident trials per backend:
one warmup and five measured, each with 256 generated tokens. All12 full
native/original witnesses match the fresh unchanged v0.6.1 control.
Both GPU arms and the quality controller exit 0.

| Backend | Prefill to first sample tok/s | Decode tok/s |
|---|---:|---:|
|Native C17/CUDA|330.00|30.13|
|Complete original v0.6.1|338.91|35.98|

These are medians of the five measured requests, physical 64-token prompt,
T1/top-k 20/top-p 0.95/seed 1234, C1, int8 KV, capacity 262144 and chunks 2048.
Decode measures255 inter-output intervals; loading and warmup are excluded.
The native decode is 16.25% lower in this control. Numerically equal output
therefore does not satisfy the unchanged-or-improved performance target.
The comparison does not isolate scheduling from kernel/dispatch/state cost;
no part of the difference is attributed to reactive behavior without a
matched measurement. A fresh physical 128K comparison is a separate point.

## Fresh physical 128K AR control

A separate fresh131,072-token prompt, T0/top-k 20/top-p 0.95/seed 1234, uses
capacity 262144, chunks 2048, int8 KV, C1 and256 generated tokens. No MTP
speculation is used in either arm. Both complete sequences match the fresh
original control, both GPU arms and the quality controller exit 0.

| Backend | Prefill to first sample tok/s | Decode tok/s |
|---|---:|---:|
|Native C17/CUDA|1600.90|25.81|
|Complete original v0.6.1|2341.08|27.91|

This is one paired trial, without a warmup; it is not a distribution or stable
performance guarantee. Native prefill is 31.62% lower and decode 7.54% lower.
The262144 capacity is separate from the physical 131072-token input.
These short/128K points qualify their complete256-output sequences, not the
entire modern2048-output/context/concurrency campaign, MTP, vision or a final
production shared-core provider. Numerical recovery leaves the native
performance target open. The next step is matched profiling of GPU stages
and host/completion gaps before changing dispatch or state policy.

## Preserve inference reactive behavior

Only `src/cuda_qmm_contract.c` changes among 179 production source/build files;
the remaining 178 hashes match the qualified MoE baseline. The generator still
reserves output credits before submission, advances bounded stages and waits
on GPU/I/O completion descriptors only when no work is runnable. Cancellation
retires submitted work before borrowed buffers are released. Scheduling,
state publication, demand/backpressure and metrics schemas are unchanged.

These contracts live in shared C17 inference and are consumed by the bench
independently of HTTP. This correction adds no inference thread, host wait or
submission allocation. Diagnostic GPU snapshots and their waits are excluded
from performance timing. Equal outputs do not establish a reactive speedup.

## Qualification and provenance

Debug, Release and ASan/UBSan each pass 9 focused CPU tests on dedicated .158.
CUDA builds succeed; synthetic QMM tests pass 30 cases in ordinary, memcheck
and initcheck modes. Mixed-mode GPU guards pass 24 cases in each mode.
All ten qualification arms and controller exit 0. The selected corrected
native/original pair and controller exit 0, reusing the verified CUDA artifact
with 180 identical compiled source files.

The complete original retains engine pin
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`, recipe pin
`4c0dea8ebe93a1d445d6a716b5a38995ff6e9362` and the sole official default patch.
Its Apache-2.0 source/notices remain separate from the native numerical ports'
recorded historical MIT ancestry. Mathematical shape/launch choices are
implemented in first-party C17; no modern source is relabeled as MIT.

Fixed native qualification capsule `74eeb7d26da56e10` verifies 389 files;
follow-up capsule `dfbb39cc5be281d9` verifies 390. The .158 exclusive persistent
lease remains device 66306/inode 35395086. Source/build/cache/evidence persists
outside `/tmp`, the original HTTP container remains STOP, and its complete
configuration/image/mounts are preserved. No .157 action, installation,
tuning, foreign signal, deployment or publication occurs.


The final collection and independent postflight verify 19,001 raw files,
13 source capsules and 514 absent owned identities including collector
retirement. All five observer binaries, the four qualified CUDA artifacts
and both parity campaign executable bindings verify. Archive SHA-256
`5843beba9c292010a78608d8e1687c9b4323863d1e7683f02570c5ac2972e72d`
and every extracted file pass locally. Current campaign GPU/ACPI peaks are
77/88 C, minimum firmware headroom 8 C; no monitor violations are recorded.
The first collector invocation exited 2 before execution due to an incomplete
source path; its local failure receipt remains separate from the successful
corrected collector and independent postflight, both exit 0.

[All command exits and selected comparisons](benchmarks/2026-10-04/dgx-ple-dispatch/decode-qualification.json),
[CPU/GPU qualification](benchmarks/2026-10-04/dgx-ple-dispatch/policy-qualification.json),
[short full outputs](benchmarks/2026-10-04/dgx-ple-dispatch/native-qmm-parity-prose-r1-outputs.json),
[128K full outputs](benchmarks/2026-10-04/dgx-ple-dispatch/native-qmm-parity-128k-r1-outputs.json),
[all timing values and scope](benchmarks/2026-10-04/dgx-ple-dispatch/summary.json),
[collection](benchmarks/2026-10-04/dgx-ple-dispatch/verification.json),
[independent postflight](benchmarks/2026-10-04/dgx-ple-dispatch/postflight.json),
[local archive/per-file verification](benchmarks/2026-10-04/dgx-ple-dispatch/local-verification.json).
