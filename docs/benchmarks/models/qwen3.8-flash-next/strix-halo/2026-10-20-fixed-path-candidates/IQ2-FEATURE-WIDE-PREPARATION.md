<!-- SPDX-License-Identifier: MIT -->
# IQ2 paired gate/up with128output features per block

R387 prepares a distinct private prefill candidate for the actual paired
IQ2_XXS shape M640/K2560 and token tiles BN64/BN128. It keeps eight wave32
groups and assigns both gate and up to each wave, covering128output features
per CTA instead of64. Current native model dispatch remains unchanged.
No GPU numerical, performance or model-quality result is claimed.

## Current costs and earlier evidence

The current R374 recovered-normal trace, independently reattributed by R375,
spends134.282113ms in48selected BN128gate/up calls and82.513424ms in48BN64
tail calls. Their combined216.795537ms is17.647079%of the1228.506627ms prefill
kernel sum. The complete routed family is31.196%; down is a separate operator.
These are PP2048/TG1 diagnostic durations, not unprofiled throughput.

The earlier four-wave paired-owner candidate retained64features per CTA.
R342 showed a small standalone BN64 component gain, but R345 original-model
and R349 real-count mixed-component comparisons were negative. R349 already
reproduced all48captured wide-before-tail maps using distinct synthetic operand
banks:227.511069to234.814427ms/pass,+3.210111%,all six measured pairs slower.
Its435full output/reference pairs,1632encoded FP64 witnesses,60hashes and exact
CPU replay passed. Actual gather locality, original operand values and model
allocation/cache context were not captured. The roadmap's stale replay leaf
is corrected; the broader microarchitectural cause remains unproved.

Current native gate/up function bodies equal those retained controls, and the
original IQ2 magnitude/sign table bytes match. This does not reassign old
timings to the recovered binary. The old four-wave instance is not retried.

## Distinct feature-reuse axis

For each128output features, the native path uses two256-thread CTAs, each
covering64features with separate gate/up waves. The new path uses one256-thread
CTA with eight paired owners. Its X grid becomes5rather than10for M640.
There is no feature tail in this admitted shape. Expert maps, token tiles,
K16order, original F16 operands/F32 accumulators, SwiGLU evaluation, coalesced
float2 stores and stage/epilogue barriers remain unchanged.

One paired owner covers16features for both projections. All eight waves
collectively own128features; both matrices' original codes and scale headers
are loaded. A shared body keeps the previous numerical expressions literal.
The previous private source reconstructs exactly after expanding that body and
reversing two generalized compile-only assertions. Recompilation preserves
both previous private kernel bodies, ABI and resource metadata exactly.

## Logical full-live input requests per128output features

| Quantity | Two native CTAs | One feature-wide CTA |
|---|---:|---:|
| Raw packed group/header requests over K2560 | 204800 B | 204800 B |
| Activation requests, BN64 | 655360 B | 327680 B |
| Activation requests, BN128 | 1310720 B | 655360 B |
| WMMA work and original encoded weight values | same | same |

For partial expert buckets, actual valid gather entries determine global
activation requests; invalid/padded rows keep the original zero behavior.
These full-live source counts are not the captured live histogram, measured
DRAM traffic, occupancy, latency or a speed prediction. No new model format,
weight mirror, activation quantization or F32-to-F16 conversion is introduced.

## Actual compile and CPU evidence

| BN | Entry | Threads | Features/CTA | VGPR | SGPR | LDS B | Scratch B | Static packets | Static barriers |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | selected native | 256 | 64 | 104 | 26 | 17536 | 0 | 1005 | 10 |
| 64 | feature-wide | 256 | 128 | 159 | 26 | 26752 | 0 | 1450 | 10 |
| 128 | selected native | 256 | 64 | 142 | 34 | 25728 | 0 | 1662 | 18 |
| 128 | feature-wide | 256 | 128 | 232 | 36 | 34944 | 0 | 2367 | 18 |

Both candidate widths compile without scratch instructions or private scratch
bytes. More work, registers and LDS per CTA can offset input reuse. Static
barrier/packet totals are not dynamic per-output costs or occupancy proof.
The complete2048-byte magnitude table and1024-byte sign table are byte-equal
in all eight original/extracted/candidate images, including current controls.
The protected recovered provider archive remains unchanged.

Four CTests pass: new and previous coordinate/shape capabilities, each normal
and ASan/UBSan/LSan. Logical enumeration covers both projections'640features,
packed groups, all activation slots, coalesced output coordinates, partial
16-row tails and invalid output rows. Unsupported shapes/formats/missing
bindings refuse without modifying the plan. These are CPU coordinate/contract
checks, not GPU ordering, span-lifetime or numerical qualification.

All builds run locally with GPU visibility masked, nice10 and at most two
build jobs. Observed CPU peak81.25C stays below the98C local bound. The source
comes from the retained MIT Gufo-derived paired prefill body and LIE fixes;
notices and the f783fedb parent pin remain. No remote stage, GPU run, model
payload read or normal-model default change occurs in this preparation.

## Remaining gate

Build a rejecting complete-array/encoded-IQ2 FP64 qualifier against the actual
native BN64/BN128 entries. Verify actual5-versus10-X-grid geometry,256threads,
all borrowed arguments, full loaded modules/tables, changed-input replay,
output guards/tails and timed outputs. Timing must retain the captured mixed
wide-before-tail envelope and every signed sample; a uniform standalone test
alone cannot justify a model promotion. Account for preparation and any added
launches. Original-model/session admission and PP2048/TG128 corpus results
follow only a qualified component improvement. MTP remains paused.

[Build, source, exact extraction and ISA receipt](../../../../../development/validation/qwen-iq2-feature-wide-preparation-2026-10-25.json).
