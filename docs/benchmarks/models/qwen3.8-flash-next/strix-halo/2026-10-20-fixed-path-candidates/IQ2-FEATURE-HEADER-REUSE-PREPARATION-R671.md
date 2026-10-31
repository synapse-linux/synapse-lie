<!-- SPDX-License-Identifier: MIT -->
# R671: current IQ2 wide128 header-reuse preparation

The private current-parent variant builds and passes CPU/static checks. It
has no GPU numerical, graph, complete-operator timing or model PP/TG result.
Normal R654 remains selected; MTP optimization remains paused.

## Measured motivation and historical counterevidence

The current R662/R663 trace charges 129.621942 ms per chunk2048 to the selected
IQ2 wide128 producer (48 calls). R670 actually captures its current first-2K
route envelope: 7023 wide descriptors plus 10050 unchanged native64 tails.
Every count/state/map is equal to R347 for this prefix. The previously tested
R349 paired-wave instance is not repeated or relabelled as missing work.

This header-reuse mechanism is historical, not a new algorithm. The old
generic 64-feature body cached a widened F32 header during fetch-side decode.
Its component was positive but the subsequent model comparison lost six of
eight depths, including 1127.232 versus 1157.600 PP at 128K. Preserve that
counterevidence. The current 128-feature/eight-wave compact-prefetch owner has
a different reconstruction and register lifetime. Requalify its actual parent;
do not transfer either the old gain or the old model regression to this body.

## One private change

Each IQ2 superblock stores one original F16 header for eight K32 code groups.
The two group lanes advance through four BK2 stages in the same superblock.
The current source reloads the same header each stage. The candidate refreshes
the existing raw-half prefetch slot only when `kb0 & 7 == 0`. The initial fetch
initializes it; commit consumes it before the next fetch. It adds no current-
stage buffer. Widening, scale multiplication and half rounding remain in the
original commit expression. There is no new quantization or weight copy.

Codes/signs/magnitudes, activation rounding, ordered K16 products, F32
accumulation, SwiGLU, input/output maps, tails, grid and barriers are unchanged.
Only the reached BN128, M640/K2560, 128-feature, 256-thread body is permitted.
The private entry reuses the existing C17 borrowed-buffer/shape validation.
Compilation without explicit qualification, for BN64 or with another private
axis is refused. No production option, selector or model caller is added.

| Logical source requests per feature CTA | Current | Candidate |
|---|---:|---:|
| Code bytes | 163840 | 163840 |
| Scale-header bytes | 40960 | 10240 |
| Total weight requests | 204800 | 174080 |

For R670's 7023 wide descriptors and five feature CTAs each, the proposed
reduction is 1078732800 logical header-request bytes. This is not physical
DRAM traffic, a bandwidth ceiling, or a predicted speedup. Original allocation
sizes and unique stored weights do not shrink. Refresh control flow and header
lifetime can cost more than the repeated cached loads they replace.

## Actual local checks

Two focused CTests pass normally and with ASan/UBSan/LeakSanitizer. The integer
pipeline checks all 65536 raw-half patterns across 40 stages/two projections/
two group lanes: 10485760 comparisons per mode. Three wrong refresh schedules
are rejected. This is integer transport/pipeline evidence, not GPU arithmetic.

Ordinary, previous wave-output, half-stage and global32 preprocessing tokens
are unchanged. The actual compiled control reproduces the selected R654
wide128 function's complete instruction bytes, full metadata and both tables.
Candidate codes/sign tables, 12 arguments, wave32, LDS, scratch, WMMA and CTA
barrier inventories agree. All three selected normal executables are unchanged.
Both HIP objects compile locally with GPU visibility masked and one build job.
The three expected nonzero compiler refusal exits and logs are retained.

| Static resource | Current control | Private candidate |
|---|---:|---:|
| Instruction packets | 2367 | 2374 |
| VGPR / SGPR | 232 / 36 | 232 / 36 |
| LDS bytes | 34944 | 34944 |
| Scratch bytes | 0 | 0 |

There are still four static 16-bit header-load sites: two initialize the
pipeline, two sit behind refresh control flow. Static site counts do not
measure dynamic executions or latency. No occupancy or physical-bandwidth
improvement follows from unchanged register/LDS resources. Build/test/audit
exit0; local CPU peak 78.125 C under the 98 C build margin.

The first publication verifier expected an older human-readable CTest summary
and exited1. Its source and log are retained. The corrected verifier reads both
saved per-test JSON records and pass statuses; no numerical code or test rerun
was needed. This reader failure is separate from the three expected compiler
refusals and from GPU qualification, which remains pending.

## Required next gate

Extend the existing same-feature mixed-route qualifier with an explicit
header-reuse identity. Reuse these exact numerical objects without rebuilding.
Bind the unchanged current native64 tail and the R670 48-map envelope; require
complete arrays and independent original-IQ2 FP64, guards/nonpadded tails,
changed-input graph replay, actual graph arguments and complete loaded images.
Then compare both orders of complete wide-before-tail operators, retaining
warmups and every signed sample. No gain floor or fitted context cutoff.
Only a supported component proceeds to a separately frozen matched canonical
PP2048/TG128 model comparison, including unchanged-path and whole-model guards.

No new .157 stage, GPU request, lease, waiter, reservation or frozen GPU scope
occurs in R671. Latest owned release is R670; no present free-device claim is
inferred from that historical receipt. A fresh bounded plan and live checks
remain required. Owner-waived leases/ports stay empty; no future grant.
The 2300 PP / 37 ordinary-AR goals remain open.

[Current actual route capture](IQ2-CURRENT-ROUTE-CAPTURE-R670.md).
[Historical scale reuse and model regression](../../../../../Q2-IQ2-PREFILL-REUSE.md).

[R672](IQ2-HEADER-REUSE-QUALIFIER-R672.md) now completes qualifier construction; actual-device results remain a separate gate.

[R673 actual GPU qualification](IQ2-HEADER-REUSE-COMPONENT-R673.md) now closes the separate operator gate;model/default admission is still pending.

[R677 actual original-model follow-up](IQ2-HEADER-REUSE-MODEL8K-R677.md) closes the model-launch and2K..8K PP/TG test gate. All147hashes/replay/retirement pass;the small mean PP rise has opposite AB/BA signs,so normal admission is not established. Earlier checkpoint-time pending fields remain historical.
