# Complete TensorFold path with shared C17 demand

The [matched current-original execution audit](DGX-EXECUTION-PATH.md) preserves
all179 production/build source hashes. The128K profile locates most prefill
difference in GPU kernel execution, with QSA/attention layouts and HC/stream
reuse still differing from the original. It does not isolate a reactive penalty
or gain. Shared credit/readiness/cancellation/drain ownership remains unchanged;
one-to-one numerical execution must precede scheduler performance attribution.

The [native QMM dispatch correction](DGX-PLE-DISPATCH.md) changes only one C17
shape policy; the remaining178 production hashes, including all shared reactive
sources, are preserved. Credits, bounded advancement, completion descriptors,
cancellation and borrowed-buffer retirement remain in inference and the bench.
Numerical/frontier recovery establishes no scheduler speedup.

The [native decode/frontier diagnostics](DGX-DECODE-FRONTIER.md) preserve all179
qualified production hashes. Credits still gate the shared native generator;
readiness, cancellation and completed-state ownership remain in the C17
inference path independently of HTTP. First/second decode observations are
exact, while later incoming state differs. Full native numerical/performance
acceptance and the final production core provider remain open; unchanged
reactive contracts and diagnostic success do not demonstrate a speedup.

The [native MoE dispatch correction](DGX-MOE-POLICY.md) preserves the shared
C17 reactive contracts and adds no inference thread, host wait or submission
allocation. All897 captured first-decode fields now match the complete
original, including its BF16 expert-pair policy. Numerical equality and full
output/performance remain separate gates; this is not a measured reactive gain.

The complete imported v0.6.1 numerical path now runs behind the shared C17
`lie_flow`/`lie_round` gate. C controls credits, bounded confirmed output,
cancellation and lifetime retirement before original admission and round calls.
Python/Torch/Triton still execute the original numerical and memory methods.
This is an intermediate integration step, not autonomous C17 model inference
or the production `lie_core_submit` provider.

The dedicated .158 comparison completes both resident arms: 37 groups and
61 requests per arm, all full token sequences equal to the qualified original
HTTP witnesses. The two demand controls add seven prefix witnesses each.
All four arms and their controller exit0. The preceding validator failure is
retained separately; it does not supply a successful campaign receipt.

The corrected adapter subsequently completes ten focused full-ID C1/8K/64K
requests with controller/container exit0. Together these successful campaigns
retain132 full witnesses and14 prefixes. Latest .158 Debug/Release/ASan/UBSan
each pass8 focused CTests, including eight integer-only original-scheduler
cases. The corrected registration cleanup runs only after request futures are
quiescent; cancelled/refused admissions are included even when they never
entered the decoder's live/drop lists.

The separate [native HC correction](DGX-HC-ORDER.md) now matches all11 first
original-weight HC GPU fields and preserves the same C17 completion/credit
contracts. It adds no host wait, allocation or inference thread. That component
qualification does not replace this complete original-path comparison or
establish48-layer native numerical/performance parity.

## Fixed geometry and definitions

Source pin17c73e189f5e6a5304cda7ea37f086f9c49b4788, recipe
pin4c0dea8ebe93a1d445d6a716b5a38995ff6e9362 and the sole official default
patch remain unchanged. Five262144-token slots, int8 KV, vision enabled,
MTP6/confidence0.6, SSD PLE, copy lookup1 and2048-row prefill chunks match the
preceding [complete C-entry baseline](TENSORFOLD-C-ENTRY.md). The same original
numerical source path and private compiler cache are used in both arms.

The prose prompt has64 tokens, T1/top-k20/top-p0.95/seed1234. Its actual
completion is296 tokens including reasoning and EOS under a2048-token cap.
The code prompt has63 tokens, T0 and2048 actual output tokens. Each C1/C2/C4
point has three group trials. Short repeated prompts can reuse original prefix
state; the request CSV retains every actual cache count. Fresh physical
8K/16K/32K/64K prompts have distinct input files and zero prefix hits in both
the pure-prefill and occupied-context controls.

Prefill is fresh physical prompt tokens divided by upstream prefill seconds.
Decode is actual completed output tokens divided by upstream decode seconds.
Aggregate throughput includes prefill, dispatch and completion in group wall
time. First confirmed sample observation at the C consumer is distinct from
HTTP-visible TTFT. External bounded cooling is excluded from request timings.
The262144 window is capacity; the largest completed physical prompt here is64K.

## Matched medians

The original C entry is the control; the reactive entry adds C credit ownership
around the same complete numerical path. Every value below is a median of
three trials, with per-stream distributions pooled at C2/C4.

| Fresh prompt | Control prefill s | Reactive prefill s | Control tok/s | Reactive tok/s |
|---|---:|---:|---:|---:|
|8192|4.1256|4.1367|1985.65|1980.32|
|16384|7.0833|7.1050|2313.05|2305.98|
|32768|13.2931|13.2890|2465.04|2465.80|
|65536|27.2524|26.7978|2404.78|2445.57|

These pure-prefill controls produce16 outputs. Their short decode interval is
retained in the raw data but is not the long-output decode benchmark.

| Occupied prompt,2048 outputs | Control prefill tok/s | Reactive prefill tok/s | Control decode tok/s | Reactive decode tok/s |
|---|---:|---:|---:|---:|
|8192|2056.48|2053.90|48.57|48.68|
|65536|2415.35|2416.21|44.70|44.90|

| Workload | Clients | Control stream tok/s | Reactive stream tok/s | Control aggregate tok/s | Reactive aggregate tok/s |
|---|---:|---:|---:|---:|---:|
|Prose|1|53.63|53.53|53.03|52.92|
|Prose|2|48.95|48.88|96.53|96.39|
|Prose|4|41.68|42.08|163.77|165.35|
|Code|1|64.96|65.01|64.83|64.88|
|Code|2|59.63|59.64|118.98|118.99|
|Code|4|51.26|51.33|204.40|204.68|

Observed decode median changes range from−0.18% to+0.95%; fresh prefill from
−0.31% to+1.70%. This campaign shows continuity at these tested points. It
does not establish a reactive speedup or explain ordinary inter-trial variation.
Concurrency throughput comes from the retained original batch engine; one
blocked row can still delay ready peers in this whole-batch integration.

[Every request and counter](benchmarks/2026-10-03/tensorfold-v061-reactive/requests.csv),
[all distributions and follow-up](benchmarks/2026-10-03/tensorfold-v061-reactive/summary.json).

![Fresh physical prefill](benchmarks/2026-10-03/tensorfold-v061-reactive/prefill.svg)

![Occupied-context decode](benchmarks/2026-10-03/tensorfold-v061-reactive/occupied-context.svg)

![Prose concurrency](benchmarks/2026-10-03/tensorfold-v061-reactive/prose.svg)

![Code concurrency](benchmarks/2026-10-03/tensorfold-v061-reactive/code.svg)

## Demand and lifetime evidence

`--reactive-credit 0 --reactive-hold-ms 250` withholds demand before original
admission. Every checked pregrant dispatch count is zero; granting credits
then preserves all seven expected output prefixes. Loading/initialization is
outside this request gate, so that counter is not a hardware-idle claim.
`--reactive-credit 1` publishes a speculative window in credited pieces while
preserving all seven expected prefixes. The measured arm uses credit8 without
an artificial delay. MTP depth and verification are never reduced to demand.

Every reactive completion retires its device-span bookkeeping pin and staged
output; confirmed/published counts equal actual output counts. The numerical
provider retains ownership of model tensors. A C pin is not a CUDA event, and
GPU preemption or device-fault qualification is not claimed. The original
round may contain several internal prompt passes; this integration adds no
gate inside those passes. See the [window and lifetime contract](ROUND.md).

The shared C gate creates zero threads. Both paths keep one original numerical
worker. C2/C4 add two/four request callers; reactive C1 has one request caller
beside the main C consumer. CUDA, libraries and the original SSD reader have
their own tasks. The read-only observer records total Linux tasks, including
external idle windows: control C1 has78, C2 varies78–80, C4 varies78–82;
reactive C4 varies78–82 and64K C1 varies78–79. It attached too late to capture
reactive C1/C2. These counts do not describe GPU inference workers or prove
that every snapshot occurs during a numerical round.

## Conversion boundary

The later [RMS FMA gate](DGX-HC-NORM.md) qualifies every captured initial
native prefill field and all248320 initial logits. Full current-v0.6.1 sampled
AR still differs at the21st output; decode numerical/performance acceptance
remains open. These private CUDA corrections preserve the shared reactive
contracts and add no inference thread, allocation or host wait.

Original arithmetic, physical prompts, output IDs and full-window behavior are
the acceptance controls for the native C17 driver. The retained native-forward
diagnostic has already located an HC reduction-order mismatch on equal
embedding inputs. Offline arithmetic reproduces all28,800 first-HC original
partial/group sums with four adjacent values per lane, unlike the preceding
native tree. This uses saved GPU captures only, including the explicitly
retained failed native observer; it is not a new numerical-port qualification
or CPU model forward. The next numerical gate is the GPU verification of that
order and the complete logits/output/performance comparison.

[Reproducible offline diagnostic](benchmarks/2026-10-03/tensorfold-v061-reactive/hc-order-diagnostic.json)
is produced by `tools/tensorfold-hc-order-report.py`, using only hash-verified
GPU captures and retained compiler artifacts.

Independent ready-row selection, the production shared-core job provider,
autonomous numerical parity and native performance remain open. MTP/vision
native work belongs to the separate forks. No HTTP deployment or publication
is implied by this experimental benchmark path.

## Evidence and retirement

The main comparison uses adapter capsulef5831a6e60a3dcca and controller
capsule028fa7ca6f4db4fc; the corrected follow-up usesa52f28d77a56e8b1.
The numerical capsule801f56ba21ff5eba and original C executable remain unchanged.
The shared C bridge SHA is identical in the two qualified reactive versions:
`6e5140238a182d39718dd991265b9dfeb7decb7f546fadd883ed2da798dbeadd`.

The persistent exclusive lease is device66306/inode35395086 on dedicated .158.
Main GPU/ACPI peaks73/84.1 C, minimum firmware headroom11 C, no thermal-policy
violations. The corrected follow-up peaks73/83.7 C with minimum headroom12 C
and no violations. The reference stays stopped with its full configuration,
image and canonical mounts preserved. No power/fan tuning, dependency install,
foreign signal, .155/.157 action, deployment or publication occurs.

Final collection verifies299 raw files,211 recorded owned identities absent
and13 immutable source capsules. Independent postflight verifies collector
retirement, the same lease available, GPU free and the reference unchanged.
Archive SHA-256:
`f1b278c7694c7bd1af3debffc262f3780ff485e2d33ffac5d4bf63a52e5157cd`.
Archive and extracted-file hashes also pass locally. Sources/builds/cache/raw
evidence are persistent outside `/tmp`.

[Collection](benchmarks/2026-10-03/tensorfold-v061-reactive/verification.json),
[independent postflight](benchmarks/2026-10-03/tensorfold-v061-reactive/postflight.json),
[local hashes](benchmarks/2026-10-03/tensorfold-v061-reactive/local-verification.json),
[CPU corrected qualification](benchmarks/2026-10-03/tensorfold-v061-reactive/cpu-corrected.json),
[preserved failures](benchmarks/2026-10-03/tensorfold-v061-reactive/failures.json).
