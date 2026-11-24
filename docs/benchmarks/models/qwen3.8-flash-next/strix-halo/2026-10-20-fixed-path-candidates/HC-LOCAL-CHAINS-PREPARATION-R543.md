<!-- SPDX-License-Identifier: MIT -->
# HC local K16 chains — R543 preparation

Status: private source/CPU/ISA preparation complete, GPU numerics and complete
operator timing unverified. Normal R509/R520 stays selected; MTP stays paused.
No GPU or model execution, remote command, speedup or quality claim.

## Paid stage and one hypothesis

Retained R508 first2048-token prefill, bound to the selected numerical path:
1222.283691ms/1539dispatches/19families, unclassified0. Routed experts are
378.228494ms, HC305.265933ms and Q8-stored SSM155.835859ms. The selected deferred
mixer is46calls/40.796161ms; the separate48call normalized-Q8 view and other HC
consumers are not this target. This does not assign all HC time to the mixer.
[Complete stage table](HC-LOCAL-CHAINS-PREPARATION-R543-STAGES.csv).

The original two K16 accumulation chains run in separate wave pairs. The new
variant keeps both as independent arrays in one wave, preserves the ten ordered
updates of each chain, then performs the same rounded low+high before the four
ordered F32 mix FMAs and original normalization/F32/F16 stores. It uses the
existing non-split-chain body with bounded operand lifetimes. No new precision,
quantization, packed mirror or model format. The native cooperative writer
mapping is retained; R540's token-strided register epilogue is not reused.

Three future runtime arms are required: selected BM256/BN128/512threads,
matched BM128/BN64/512threads, local BM128/BN64/256threads. The old R531
BM128/BN128/512thread kernel is also embedded solely to verify its unchanged
complete function/metadata, not as the final matched geometry or model caller.
R533's slower retile and R542's slower register epilogue retain their scopes.

## Resource budget and retained design failures

The initial BM128/BN128 local variant uses256VGPR,88scratch bytes and57VGPR
spills. Shortening operand lifetimes alone leaves256VGPR/76scratch/54spills.
Both compile/CPU checks pass, but their resource goals fail; objects, source
and full disassembly remain locally. Neither was run on the GPU. Reducing the
token tile to64 in BOTH new matched/local arms limits local accumulator state
to64F32values/thread and removes spills in the actual final object.

| Arm | Threads | VGPR | LDS bytes | Scratch bytes | Static barriers | Packets |
|---|---:|---:|---:|---:|---:|---:|
| parent | 512 | 242 | 24576 | 0 | 26 | 3817 |
| legacy | 512 | 162 | 18432 | 0 | 26 | 3326 |
| matched | 512 | 114 | 18432 | 0 | 14 | 1820 |
| local | 256 | 181 | 18432 | 0 | 10 | 1703 |

[Complete static resources](HC-LOCAL-CHAINS-PREPARATION-R543-RESOURCES.csv).
All arms use wave32 and the full11explicit-argument/344byte ABI. Final matched
and local have14/10static barrier sites and4/8static WMMA sites; fewer waves
each execute both chains. Static counts are not dynamic execution or speed.

Charge the retile: final arms each have2560CTAs versus640native. Original
up weights are6553600B, low input1310720B. Source-requested A+B delivery is
157286400B native versus314572800B for EACH final arm. Gate-LDS source requests
are335544320B native/matched versus167772160B local. Source barriers/CTA are
44native,32matched,28local. These are derived requests, not physical DRAM/cache
traffic, occupancy or an achieved bandwidth ceiling. The extra global requests
and higher local register count versus matched must be paid in complete timing.

## What is verified and what remains

Four CTests pass, normal and ASan/UBSan/LSan outside sandbox. Integer labels
cover15728640output indices,12deliberately wrong chain maps and138actual ABI/
geometry refusals. The retained strict borrowed-span tests pass in both modes.
These are CPU ownership tests, not numerical inference. Final global private
flags1/2/3 all compile-exit1 as required before changing the native translation
unit. All24native complete device bodies/full metadata,20public host bodies
and the old R531 function/full metadata remain exact. The native source body
is recovered byte-exact by removing only the new private branches.

Local builds are GPU-masked,nice10,max2jobs,CPU limit98C; maximum observed
temperature80.500C. Original R509 bench/server/captured hashes match.
There is no model selector or automatic fallback to this variant.

Next build the exact-object full producer/injection/down/mix numerical qualifier
for all three arms, with actual shared half/HC-gate arenas, in-place injection,
complete arrays, FP64 witnesses, changed-input graphs, rejecting controls and
loaded whole-image binding. Only then freeze a bounded GPU scope and compare
complete operator timings against both controls, retaining every warm/slow and
AB/BA sample. Only a useful result proceeds to the shared C17 model caller and
canonical PP2048/TG128 context curve. No GPU scope is frozen or admitted here;
R542 remains the last released scope. Broader P05/2300PP/37AR remain open.
