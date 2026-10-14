# Deferred MoE, shared HC buffers and final readout candidate

The original v0.6.1 TensorFold path remains completely imported and unchanged.
This candidate connects its pending-branch/residual/finalization flow in the
native C17 model graph. The fresh frozen-source qualification completes all28
CPU/CUDA arms, with448 archive members and independent postflight verified.
Synthetic guard/copy/in-place/graph controls pass; the same-binary full128K
comparison matches all548 observed fields,256 full logits and256 output IDs.
Separate uninstrumented controls also finish0. All four collections/postflights,
1867 archived members and direct local raw byte comparisons verify. Complete
execution conversion and performance acceptance remain open.
The preceding source-bound128K qualification belongs to commit2203a51.

## Original sequence and current candidate

The authoritative imported reference is
`third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/forward.py`
at17c73e189f5e6a5304cda7ea37f086f9c49b4788, specifically `_pre_moe`,
`layer_forward`, `_writeback` and `finish`.

| Boundary | Preceding native sequence | Deferred candidate |
| --- | --- | --- |
| Layer MoE | Immediately blends into a separate residual bank | Keeps Y/weights/MLP injection until the next first HC |
| Next first HC | Recomputes unbranched PSS/readout | Folds preceding MoE directly into first HC write/norm/readout |
| HC workspace | Independent mutable arrays for each HC | Same-role mutable scratch/PSS/H shared; separate injections and weights |
| PLE | Separate residual output | Flushes pending MoE before arena overwrite; exact in-place H/output |
| Finish | Uses last layer's already blended H | Copies H into separate final streams, then folds last pending MoE |
| Selected prompt row | Borrows last PSS row | Copies selected PSS into row0, then reads out selected final streams |
| No-logits prompt pass | Seals without final mixer | Runs final mixer/check without vocabulary projection or output loan |

The pending descriptor is copied by the owner after successful submission only.
Its device loans belong to the admitted graph arena and borrowed stream, not a
published model-state frontier. First-HC validation proves preceding operands
are disjoint from that HC's writes before consumption. Later stage scratch may
reuse consumed operands in stream order. A PLE request with no host input
retains pending metadata, arena, state hold and weight pin; repeated readiness
requests submit no numerical work. With input available, the boundary writeback
precedes the host-to-device raw copy. Cancellation retains all outstanding
loans until explicit completion/retirement or failed-owner drain.

`lie_cuda_linear_layer_deferred_*` and `lie_cuda_attn_layer_deferred_*` require
exact shared H/PSS and same-role mutable HC aliases. Injection/scale/weight and
unrelated spans stay disjoint. The old complete/immutable layer APIs retain
all existing alias checks and arithmetic ordering. The additive in-place PLE
API permits only exact H/output equality; its gate consumes old H first, and
convolution reads each residual element before writing it, with other-row
operands in separate gated/normed arrays. Prefix tail output remains separate.

The final copy is a first-party guarded exact-byte CUDA primitive with a C17
loan validator. It performs no model arithmetic. A nonzero persistent upstream
flag suppresses operand reads/writes; no guard reset occurs. The new copy now
passes exact-byte and uninitialized-operand guards in ordinary execution and
memcheck/initcheck/racecheck/synccheck controls.
Readout-only finalization uses the previously prepared head API while keeping
`head_done` false, so HEAD_NONE cannot expose stale logits even after READY.

## Resource, numerical and reactive boundaries

The old admitted arena offsets remain reserved. Actual HC loans share mutable
scratch, but unused reserved regions are not claimed as a memory reduction.
The graph retains H separately from final streams and uses two persistent
status words to prevent scratch reuse from overwriting an upstream fault.
Layer candidate checks still aggregate branch/plan faults, recurrent/cache
candidate status and pre-MoE H/PSS; deferred APIs do not promise a materialized
final residual. Final selected mixed/logits checks precede publication. Synthetic
device faults in the new complete graph pass both PLE placements; actual128K
state/logit evidence covers the documented equivalent observed boundaries.

No inference allocation, host wait, extra thread, HTTP dependency, new state
commit or public metrics schema is added. Existing write/norm/upmix counters
remain successful selection counts. Observer waits are excluded from future
performance controls. C1 throughput, concurrency benefit and reactive serving
responsiveness remain separate measured hypotheses.

## Local validation and remaining gates

Seven focused Debug and seven ASan/UBSan fixtures pass: linear and attention
layer contracts, PLE, graph owner, model I/O, HC and HC prompt. Each new layer
flow injects all eight submission failures, verifies no new final writeback,
rejects malformed incoming/shared loans and preserves output metadata on error.
Graph fixtures cover78 bounded PP/TG/KV/full/last/no-logits cases,12 capacity
refusals, adjacent GDN/attention flow, PLE before any pending branch, PLE after a
pending branch, repeated readiness, cancellation while waiting and all actual
recorded creation/submission/retirement failures. Guarded-copy contracts reject
partial overlap, short/wrapping loans, invalid guards and missing streams.

LSan is disabled locally for the existing ptrace environment; ASan/UBSan remain
active. First local CTest exit8 is preserved in
`evidence/native-deferred-flow-local-r1`: a test assumed PLE at layer1 while the
canonical fixture has it at layer0. Corrected fixtures additionally exercise
layer1 and cancellation with a live preceding branch; r2/r3 and final source-
bound r4 retain actual exit codes. These fixtures perform no model arithmetic.
[Local proof and exact source bindings](benchmarks/2026-10-04/dgx-deferred-flow/phase.json).

The subsequent campaign freshly acquires the persistent .158 lease and binds
200 runtime files:16 named changes and three additions relative to the preceding
197-file snapshot. Every preceding numerical kernel remains unchanged. All16
CPU fixtures pass Debug/Release/ASan/UBSan with LSan enabled. Host-driver and new
exact-copy NVCC compilation pass; the complete CUDA build and all28 arms finish0.
Attempt r1 preserves compiler1/controller125 for driver indentation, followed by
the formatting-only correction and fresh r2. It ran no model or heavy CUDA build.

The GPU driver prepares six exact-copy cases, four in-place/disjoint PLE pairs,
and21 uninitialized-operand guarded cases. The existing graph GPU fixture now
supports both PLE placements0/1. Ordinary plus memcheck/initcheck/racecheck/
synccheck coverage requires15 additional GPU arms; the complete campaign requires
28 arms including retained original private controls. All28 finish0. Each of the
15 additional GPU arms' actual output is independently checked: six copy cases,
four PLE pairs,21 uninitialized guards and16 graph cases at each placement.
Retained original controls match47 fields and60 guards per control,282 byte
witnesses in total. All437 compiled source files/200 runtime files and nine
artifacts remain bound to the frozen source; preceding numerical kernels are
unchanged. Collection and independent postflight0 verify374/375 retired process
identities, GPU free, reference STOP/configuration stable and the original lease
identity. Every448 archive member and the21,006,115-byte transport verify locally.
[Actual qualification receipts](benchmarks/2026-10-04/dgx-deferred-flow-qualification/qualification-summary.json).

Full128K observers additionally count actual deferred selections:
11484 linear,3828 attention,14674 incoming branches and63 no-logits readouts over
319 windows. All expected counts are now observed. Model
capsuledf3280a357141f89 runs as `native-deferred-flow-state-logits-r1` after
all qualification/collection gates pass. The real CUDA-header ASan/UBSan observer
build, native capture and unchanged-original capture each finish0.
Source/binary/28-arm gates prevent substituting preceding
qualification. Local11 Debug/11 sanitizer fixtures,
39 metadata rejection cases and private-declaration observer syntax checks pass;
none establishes GPU numerical or model execution.
[Source-bound preparation and live observation](benchmarks/2026-10-04/dgx-deferred-flow-preparation/preparation.json).

The prepared collector independently binds the exact current-source manifest,
28 completed arms and nine artifacts. It requires each of the15 additional GPU
controls' actual output, including16 graph cases at each PLE placement. Model
collection rereads all548 native/original byte pairs and256 actual eight-byte
token/status records; performance collection recomputes PP/TG from raw request
intervals. Every archive member/name/hash/size and independent process/reference/
lease postflight remains required. Complete conversion/performance flags stay
false; collection is not broader engine acceptance.

Nine private CPU corruption fixtures pass, rejecting incomplete/stale campaigns,
wrong actual dispatch counts, altered raw bytes, token/status failures, changed
timings, unsafe/duplicate/missing archive members and mismatched postflights.
A separate read-only replay of the preceding source-bound128K archives verifies
1402 members,1352 raw files,548 pairs,256 full logits and256 actual sample records.
That replay qualifies verifier behavior on preceding data only. It does not run
or numerically qualify the current deferred candidate. Collector capsule
08aeeecdb53b5436 completes all four collections and independent postflights0.
Native/original/performance archives follow after both measurement arms finish,
without archive I/O concurrent with performance measurement.
[Collection preparation and historical replay](benchmarks/2026-10-04/dgx-deferred-flow-collection/preparation.json).

The current admitted campaign must complete these gates:

1. Completed: frozen current-source CUDA build, complete graph/copy/in-place
   guards, host/CUDA sanitizers and qualification archive/postflight. Every
   failed command and exact exit code remains preserved.
2. Completed: full current-original128K committed/equivalent-frontier
   state, all256 full vocabulary logits and sampled IDs, with actual deferred
   and fused-selection observations. Every548 field is byte exact; both model
   raw archives and direct local byte comparisons verify.
3. Completed: separate uninstrumented paired AR controls on that exact candidate
   binary, matching physical131072/output256/chunk2048/KV8/C1 and draft off.
4. Completed: preserve and independently verify all sources, artifacts, raw
   captures and process/lease retirement. Acceptance remains limited to this
   execution group and the documented observed boundaries.

## Same-binary128K numerical and uninstrumented controls

The fresh observer/native/current-original campaign completes all three arms/
controller0. All548 equivalent-frontier fields are byte exact, including all256
complete248320-element BF16 vocabulary vectors and all256 actual sampled IDs.
Raw captures contain1352 files/5,154,648,640 bytes. Actual owner counters select
6144 original write/norm and6144 original upmix calls; the expected deferred
counts above are now observations. [Numerical/source receipts](benchmarks/2026-10-04/dgx-deferred-flow-qualification/model-summary.json).

The prefill state frontier is131072. Late GDN input corresponds to131326 already
accepted tokens; final cache/PLE/history corresponds to131327. The last original
recurrent row remains pending and is deliberately excluded from comparison with
a differently published native candidate. This is evidence at equivalent
observed boundaries, not acceptance of all pending-state/replay semantics.
The remaining multi/tree conversion must preserve the original pending loans
and replay publication, including completion/cancellation ownership.

The separate uninstrumented campaign completes both arms/controller0, with the
complete256-token output equal. Observer wrappers/diagnostic waits are absent.
There is one serial pair, zero warmups, C1,131072 physical prompt tokens,
262144 capacity,2048-row chunks, int8 KV,16 native I/O workers and drafts off:

| Measured request | Native C17/CUDA | Current unchanged TensorFold |
| --- | ---: | ---: |
| Prefill to first sampled output, tok/s | 1851.209 | 2345.699 |
| Decode over255 inter-output intervals, tok/s | 26.142 | 31.094 |

Native/original ratios are0.78919 for prefill and0.84075 for decode. A single
pair with uncontrolled filesystem/thermal history is not a repeatable gain,
causal attribution, MTP/reactive improvement or complete performance acceptance.
The preceding checkpoint's1828.688/26.095 native rates belong to its different
frozen source and earlier paired run; they do not establish a measured ablation.

## Raw archive closure and remaining complete conversion

Qualification/native/original/performance collections and independent postflights
each finish0. They verify448/832/571/16 members and374/375,6/7,6/7,3/4 retired
owned identities respectively. Every1867 member and four archive transports
verify locally. A further direct local streaming comparison, without extraction,
rereads all548 field pairs and256 eight-byte device samples from the two model
archives:5,154,648,640 captured bytes, all exact with zero sample status words.
The two physical-history fields use lossless signed64 host ID representation;
the remaining captured state/logit fields are GPU-produced. All source/artifact
bindings and model/reference configuration stay stable, the original persistent
lease remains unchanged, and final postflight confirms GPU free/reference STOP.
[Complete phase and direct-byte receipts](benchmarks/2026-10-04/dgx-deferred-flow-qualification/phase-completion.json).

This group's qualification is complete at those observed boundaries. The three
remaining execution groups are GDN/attention multi/tree/prefill and pending
replay publication, batched forward/context growth/PLE
read-ahead and CUDA Graph preparation/selection/fallback. Final256K/1M actual
model admission,2048 outputs, concurrency, broader quality and performance
remain open. MTP and vision belong to the other forks. Existing imports,
qualified snapshots, model files and previous receipts are not modified.
