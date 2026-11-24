<!-- SPDX-License-Identifier: MIT -->
# Local eight-block Q8 panels for SSM — October21

The new load-layout experiment is numerically exact but the complete operator
is2.205338% slower in balanced timing. It remains diagnostic-only. Native SSM
and the previously qualified C17 buffered table I/O remain selected. No model
inference, allocation of model mirrors or PP/TG claim follows this result.

## One changed axis

Original Q8_0 stores32 codes and a half scale in each34-byte block. The new
layout places eight original scale bit patterns in16bytes, followed by eight
32-byte code payloads. Each272-byte panel and each code payload starts at a
16-byte boundary. Total bytes stay44,564,480per16384x2560matrix. Unlike R106's
planar mirror, scales stay near their eight payloads rather than in a separate
2.5MiB tail. There is no requantization or half-weight expansion.

The source and mirror coexist: another44,564,480bytes per tensor, potentially
1,604,321,280bytes across36SSM tensors. This model allocation is **not made**.
Packing is preparation, measured separately; it is neither free nor per-token.
Consumers borrow spans only after successful pack completion, and every graph
must retire before storage is freed. C17 validates shape,budget,alignment,
overlap and bounds without allocating. Unsupported requests refuse unchanged.
The model file stays read-only.

BM256/BN128/BK2/WM8/WN1, wave32, Q8-to-F16 reconstruction, sequential K16 WMMA,
convolution, history and tails are shared with the retained parent. All22parent
device-function bodies are byte-identical. A single new projection plus the
separate pack kernel are diagnostic code, absent from default selection.

## Static findings and CPU gates

| Resource | Native | Panel8 |
|---|---:|---:|
| VGPR |220|219|
| SGPR |19|21|
| LDS bytes |49152|49152|
| Private scratch/spills |0|0|
| Kernarg bytes |160|160|
| Static instructions |3877|3925|

Both bodies already emit128-bit global loads. This does not demonstrate fewer
load instructions or actual DRAM transactions; the hypothesis is scale/code
locality versus extra address arithmetic. No measured bandwidth ceiling or
occupancy claim is available. The retained R78 exact variant cost147.679ms/
36calls is historical, not a new R136/R140 time attribution.

Two focused CTests pass normally and the same two pass ASan/UBSan/LeakSanitizer.
The initial sanitizer attempt exits8 because LSan refuses sandbox ptrace; its
log remains. The untraced retry exits0 with leak detection enabled. CPU coverage
includes every panel-byte owner, field corruption, budget/shape refusals,
alignment and overlapping spans. Twelve checker negative controls reject bad
selection, graph shape, packing coverage, timing,witnesses and full arrays.
The old planar log contract remains accepted unchanged. Tiny private staging
fixtures also reject wrong inventory/hash before any GPU command.

## Complete numerical and performance evidence

All65536half-scale encodings and256signed codes per scale are packed bit-exactly,
including signed zeros, subnormals and nonfinite scale bits. Nonfinite scales
are packing-only, not matrix arithmetic tests.22complete projection/convolution
array pairs match, including guards, required stores and inactive tails.
44FP64 witnesses pass;22deliberate one-bit corruptions reject;16invalid apply
bindings refuse before stores. Three changed-input graph continuations pass.
The captured graph has exactly4kernel nodes, all256threads, two distinct
projection functions and the common boundary kernel. This is a synthetic
launch witness, not a model profiler trace.

Timing rotates three distinct source/mirror banks and separate output arrays.
All48timed complete outputs match archived complete references before reuse.
Two warmups are marked; all six measured pairs and slow samples are retained.
Packing takes1.000036ms for exhaustive-bit data and0.512587ms for finite data.
It is outside the repeated operator timer and must be charged separately if a
future design admits a persistent mirror.

| Complete SSM call | Native | Panel8 | Change |
|---|---:|---:|---:|
| Mean latency |4.447782150ms|4.545870783ms|+2.205338%|

| Round | First | Native3calls ms | Panel8 3calls ms |
|---:|---|---:|---:|
| 0 (warmup) | native | 13.5729876 | 13.6450272 |
| 1 (warmup) | panel8 | 13.4357910 | 13.3083944 |
| 2 | native | 12.9334431 | 13.6702652 |
| 3 | panel8 | 13.5479879 | 13.3913918 |
| 4 | native | 12.9281626 | 13.8242207 |
| 5 | panel8 | 13.5617476 | 13.4675493 |
| 6 | native | 13.3503132 | 14.0300159 |
| 7 | panel8 | 13.7384243 | 13.4422312 |

Only3/6pairs favor panel8, all candidate-first. The strong order interaction and
negative balanced aggregate establish no reproducible benefit. Retain these
positive cells too; this is not a minimum-gain threshold or permanent rejection
of every local-panel algorithm. It rejects promotion of this exact design.
No full-model comparison is started for this component-negative candidate.

## Retention and closure

Plan `0919a5a7e5dc5194012dc5d8f9e9e74c423fcec727a3a0d1d703ea93ae98fa3f`;
strong `c9d4eac2af19d4dd4b51724159922ddfee47925e23856af20865365a36e76343`;
release `f7ffb3c55e48073124763d7d8c0b39ddf480d352ee2df9dc1fdb3c38e5e7fbf7`.
21hashes verify:20local plus the complete raw gzip retained remotely. A fresh
GPU-masked CPU replay reads every raw array after release and reproduces the
frozen review exactly. The raw archive is not claimed collected locally.
Two external scans find owned PID/start/groups absent and KFD empty; model
metadata and registry tail match. Standing original-FD/GLM-off waivers apply,
with no held-five-FD claim. No new job or future reservation exists.

[Portable qualification](../../../../../development/validation/qwen-ssm-panel8-2026-10-21.json),
[provenance](../../../../../../third_party/gufo/qwen-ssm-panel8.json).
Local evidence: `evidence/q2-ar-prefill-recovery-20261019/r141-ssm-panel8/`
and `r142-ssm-panel8/`. Broader2300PP/37ordinaryAR goals remain open; MTP
optimization stays paused. Next work moves to a distinct remaining HC
producer/consumer boundary rather than repeating load-layout permutations.
