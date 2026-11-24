<!-- SPDX-License-Identifier: MIT -->
# R673: current IQ2 header reuse improves the complete mixed operator

Both synthetic gather distributions improve in their means and both execution
orders. Retain the exact numerical object for a matched original-model test;
normal R654 remains selected. No minimum gain threshold is applied. This is a
small measured operator result, not a model PP/TG or task-quality result.

| Gather | Native ms | Header reuse ms | Latency change | Faster measured pairs |
|---|---:|---:|---:|---:|
| gather0 | 222.181198333 | 221.570707056 | -0.274772% | 6/6 |
| gather1 | 222.766906167 | 222.287302000 | -0.215294% | 5/6 |

| Gather | Execution order | Latency change |
|---|---|---:|
| gather0 | AB | -0.158089% |
| gather0 | BA | -0.391196% |
| gather1 | AB | -0.223894% |
| gather1 | BA | -0.206708% |

Every one of the 16 pairs is retained: four declared warmup pairs and twelve
measured AB/BA pairs. One measured pair is unfavorable. Ranges and all signed
samples are available below; means are not confidence intervals. Overlapping
timings are retained and no cause-specific occupancy/cache/bandwidth result is
inferred. The observed benefit is retained despite its small magnitude.

Each arm times three complete passes over 48 separate encoded-weight/output
banks, with two equal full-pass conditioning calls and the same wide-before-
tail order. This is eager stream-synchronized complete-operator wall time,
including its original C17 boundary. Archive/copies/oracles/graph construction
are outside the interval. It is not a graph-only event microbenchmark or a
conversion from kernel milliseconds into model t/s.
Observed command CPU/GPU peaks are 77.500/79.000 C, under the
frozen CPU 100 C bound. No clock, power, driver or host tuning is performed.

## Actual correctness and binding

Both fixtures and the frozen independent review exit0. All 870 complete array
pairs, 3264 original-IQ2 FP64 witnesses, guards, nonpadded tails and required
stores pass. Two actual graphs retain 384 nodes, 382 edges and 4608 explicit
argument values, with six changed-input replays and 42 invalid-binding refusals.
All three complete actually loaded images match their frozen expected bytes.
Full saved GPU-masked CPU replay reproduces the unchanged frozen review;
all 86 artifact hashes are verified before/after replay.

R672 links the exact saved R671 candidate and the actual selected R654 wide128
and native64 objects without numerical recompilation. The header's raw F16
bits are reused over four BK2 stages; widening, original scale products/rounding,
ordered WMMA/F32 accumulation, SwiGLU and all native64 tails remain unchanged.
No weight mirror, new format, quantization or precision conversion is added.
The current control has exact selected instruction bytes and full metadata.

The 48 count/state/maps are verified by the new R670 current-model capture.
The operands here are synthetic. They are not captured model activations or a
quality evaluation. The historical generic scale-reuse model regression remains
valid for its old instance; this current 128-feature compact-prefetch result
does not erase it or establish a whole-model benefit.

## Closure and remaining gate

One masked preflight, two fixtures, frozen review and original driver exit0.
The two raw gzip archives stay on .157 and are rehashed and fully replayed
there, GPU-masked; metadata and loaded images are collected locally. No local
raw-array copy is claimed. Two external scans find owned PID/start/groups
absent, KFD empty, unchanged boot/model metadata and exact registry links.
These scans precede CPU replay; no extra later scan or waived-port/lock action
is claimed. Owner-waived leases=[]/ports=[]; no owned GPU work, lease, waiter,
reservation or future grant remains. No original-model inference, remote
build/install/tuning/conversion/model hash/cleanup occurred in this scope.

Admitted 2026-10-31T18:04:46.822760+00:00, supervisor 194772/start
87105615; released 2026-10-31T18:09:55.837793+00:00.
Plan `4341d5d1423c49a7d6d699465480ae39bfdcbf906970abfd800ab14c5b0bb5d5`.
Strong `6bafe4cbe1235f7dd10f119e60fe63c573340f06fa9e5d6981395aae851ac039`.
Release `461c77f9d19e04c949bd44a50303176341d5d2fa210007dee838bb376807cbae`.

Next, connect this exact qualified object to the shared C17 model owner for
bench/server/captured clients, preserving all unsupported phase/shape/format
fallbacks. Then run the canonical C1 AR PP2048/TG128 corpus-walk comparison,
matched inputs/cache/process lifetime and all signed warmup/measured samples.
Keep model-wide preparation, numerical-image residency, actual launches,
output/unchanged-path guards and model timings separate. Do not select a
production default or infer an end-to-end gain from these operator numbers.
MTP optimization remains paused; the 2300 PP / 37 ordinary-AR goal remains open.

[All warmup and measured pairs](IQ2-HEADER-REUSE-COMPONENT-R673-SAMPLES.csv).
[Exact qualifier construction](IQ2-HEADER-REUSE-QUALIFIER-R672.md).
[Source, static resources and historical counterevidence](IQ2-FEATURE-HEADER-REUSE-PREPARATION-R671.md).

[R677 actual original-model follow-up](IQ2-HEADER-REUSE-MODEL8K-R677.md) closes the model-launch and2K..8K PP/TG test gate. All147hashes/replay/retirement pass;the small mean PP rise has opposite AB/BA signs,so normal admission is not established. Earlier checkpoint-time pending fields remain historical.
