<!-- SPDX-License-Identifier: MIT -->
# Exact F32 normalized view for HC Q8 publication

R218 qualifies a complete synthetic HC producer, down/SiLU and up/mix sequence
on gfx1151. It preserves original F32 values and the existing F16/Q8 publications.
This is a component result. The selected model and production defaults stay unchanged.

| Complete chain, PP2048 | Parent | Candidate | Change |
|---|---:|---:|---:|
| Latency per call | 3.644056 ms | 3.300989 ms | -9.414% |
| Reciprocal throughput | 1.000x | 1.103929x | +10.393% |

Six of six measured pairs improve. Two predeclared warmups and all six measured
pairs remain in the portable record. Each arm times four complete chains, with
alternating first arm; allocation, initial transfers and CPU checking are outside
both event intervals. No model token/s or bandwidth limit is inferred.

## What changes

The producer retains the F32 residual, existing normalized F16 down input and
ordered next-injection publication. It omits the separate normalized F32 global
store. The Q8-publishing mixer reconstructs the original F32 value as:

```text
factor = F32(scale * gamma)
normalized = F32(residual * factor)
```

Both round boundaries remain explicit before the existing mixer FMA. This is
not an F32-to-F16 approximation. At 2048 rows, one boundary elides an 80 MiB
store and adds 32 KiB of four-stream scales; additional gamma loads and arithmetic
are included in complete-chain timing. The synthetic F32 allocation remains
poisoned to prove it is unwritten. This does not claim an 80 MiB allocation saving.

## Failure and correction

R217 fails the first 96-row up/mix output after exact producer and down outputs.
The failed result, actual exit 1, hashes and independent release are preserved.
R218 adds explicit reconstructed F32 round boundaries under fast-math. A concrete
CPU triple distinguishes multiply reassociation; the corrected GPU comparisons pass.
No tolerance is relaxed and no failed sample is reclassified as performance evidence.

## Numerical and execution gates

All 120 complete GPU-output pairs and 15 separately labelled CPU-normalized
reconstruction pairs match exactly: 2,591,589,536 compared bytes. The GPU fixture
checks every reconstructed normalized value; the independent saved-data replay
also recomputes 462,900 values from retained actual GPU residual/scales and gamma.
The CPU reconstruction is not described as an omitted candidate GPU output.

Cases cover 96/97/127/128/257/1024/2047/2048/2049 rows, partial tiles, zero/tiny
inputs and signed gamma. Five graph replays validate six nodes and five actual
kernel function identities, grid/block geometry and changed-input replay. Exact
input/next injection alias, read-only inputs, poison guards, finite outputs,
entire Q8 padding/scale bytes and checked teardown are required. Three local
CTest cases, ASan/UBSan bindings, 21 review negatives and 16 frozen-runner/stage
negatives pass. Initial local fixture failures remain in the evidence.

All 44 native device functions and resource metadata are unchanged. The new
consumer uses 256 VGPR / 24,576 LDS bytes; the producer uses 73 VGPR / 41,472
LDS bytes. Both have zero private bytes. These are compiled resource counts,
not achieved occupancy. Local guarded CPU peak is 85.875 C.

## Closure and remaining integration

Frozen review, full CPU saved-array replay, all 20 hashes and independent external
retirement pass. The 2.6 GB decoded arrays remain hashed on the target; metadata,
complete output hashes and summaries are collected locally. No model inference,
whole-model hash, conversion, remote build, installation or tuning is performed.

Strong closure `666a7ee7c69af51808b3911aa8f93e8c78e6799bc42de01db67f59249a699f95`;
release `45e294b7ef0af763909743511d71667ad819fdcd454f6a67d75b999a9e1f8d1c`.
Two owned PID/start/group scans, empty KFD, ports, unchanged model metadata and
the exact registry tail pass. The owner FD waiver applies without a lock claim.
No GPU job or future grant remains in this scope.

P05 remains open until shared C17 lifetime/half-cache ownership, actual shared
bench/server selection, native tracing/steering fallbacks and original-model
PP2048/TG128 performance are qualified. AR and MTP are outside this candidate.
All 16 proposal families remain open.

[Portable result, raw timings and output hashes](../../../../../development/validation/qwen-hc-q8-normalized-view-2026-10-22.json)

## Production entry and actual half-arena qualification

R219 calls the production numerical APIs through the shared C17 borrowed-span
contract. The normalized and mixed F16 roles use the same allocation, matching
the actual model scratch layout. The full allocation is compared, including
its rewritten mixed prefix, untouched normalized tail and true GPU guards;
a separate derived slice with fabricated guards is not reported.

All 105 complete GPU-output pairs and 15 CPU-normalized reconstruction pairs
match: 2,483,442,976 compared bytes, five graph replays and 462,900 independent
F32 witnesses. The complete three-kernel latency is 3.713731 to 3.265379 ms
(−12.073%), six of six measured pairs favorable. Native and all 46 prior-qualified
device bodies/resources are identical; one anonymous-namespace symbol is
explicitly mapped. No algorithm is duplicated in the qualifier now.

All 20 hashes, independent saved-array CPU replay and external release pass.
Strong `2dfe253dc5fc8f846a0bd91977634cb873976627e7811af309b9f37a45b9be7f`;
release `bb5dbac7a496acde60d67ae47365b33df5e3a30eba07dd57074426bb073ab8e0`.
This remains a component result, not a model token/s measurement. The R220
shared bench/server diagnostic is built; all 32 original module multisets,
1,235 device-function occurrences (1,040 unique symbols) remain identical,
and only the two qualified functions are added. Module order and duplicated
internal symbols are handled explicitly; these counts are not operation counts
or evidence that a larger kernel count causes speed. Model launch proof and
PP2048/TG128 throughput remain pending.

[Production-bound result and raw timings](../../../../../development/validation/qwen-hc-q8-normalized-view-production-2026-10-22.json)
