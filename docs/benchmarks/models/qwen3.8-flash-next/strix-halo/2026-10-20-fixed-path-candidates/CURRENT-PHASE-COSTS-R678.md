<!-- SPDX-License-Identifier: MIT -->
# R678: current closed R677 phase attribution and HC source pricing

CPU/read-only re-analysis of both hash-verified closed R677 traces. All194kernel
and58family rows,raw CSV hashes,phase interval totals and signed inventories
verify independently;zero unknown duration. This is not a new GPU/model run or
new PP/TG result. The OFF arm is the current R654 numerical parent with the same
private comparison executable/host residency as R677,not a newly benchmarked
bare normal binary. Preparation,prefill and one actual diagnostic decode step
remain separate. No physical DRAM/occupancy ceiling is assumed.

## OFF prefill per2048-token chunk

| Family | Kernel ms/chunk | Share | Calls/chunk |
|---|---:|---:|---:|
| routed experts and preparation | 376.102481 | 29.5726% | 288 |
| HC projection and mixing | 302.357114 | 23.7741% | 292 |
| dense Q8/F16 matrix projection | 297.289935 | 23.3757% | 218 |
| GDN and PLE recurrent state | 123.020220 | 9.6730% | 257 |
| attention and indexer | 108.408447 | 8.5241% | 117 |
| Q8 and small dense projection | 48.137062 | 3.7850% | 82 |
| Q8 activation quantization | 5.261065 | 0.4137% | 25 |
| normalization | 5.016320 | 0.3944% | 15 |
| expert router | 3.007540 | 0.2365% | 48 |
| activation and casts | 1.364995 | 0.1073% | 4 |
| expert counts and combine | 0.798920 | 0.0628% | 49 |
| runtime buffer operations | 0.585943 | 0.0461% | 242 |
| embedding | 0.442469 | 0.0348% | 1 |

The largest single prefill body is Q2down149.389102ms,followed by SSM145.756225ms.
HC is302.357114ms/chunk;HCdown contributes87.671889ms/96calls,6.893569%of
prefill kernel time. HC's source shape/caller is independently priced below;
remaining families need their own byte-pricing evidence before a bandwidth
ranking. Do not restore the older claim that SSM is this trace's largest body.

## OFF decode per actually observed step

| Family | Kernel ms/step | Share | Calls/step |
|---|---:|---:|---:|
| Q8 and small dense projection | 18.932713 | 55.4016% | 303 |
| HC projection and mixing | 7.035256 | 20.5868% | 290 |
| routed experts and preparation | 4.793240 | 14.0262% | 96 |
| GDN and PLE recurrent state | 1.201650 | 3.5163% | 149 |
| attention and indexer | 1.142095 | 3.3420% | 96 |
| Q8 activation quantization | 0.425467 | 1.2450% | 314 |
| expert router | 0.281352 | 0.8233% | 48 |
| expert counts and combine | 0.165594 | 0.4846% | 48 |
| activation and casts | 0.111958 | 0.3276% | 109 |
| normalization | 0.069475 | 0.2033% | 18 |
| runtime buffer operations | 0.007400 | 0.0217% | 1 |
| embedding | 0.007360 | 0.0215% | 1 |

The divisor is independently confirmed by one Embed,48routers,36GDN and12dense
attention calls. Do not divide this TG1 diagnostic by TG128 from the separate
throughput commands. Initial verifier's broad AttentionKernel substring also
matched PrepareAttentionKernel and exited1;the saved corrected verifier uses
the exact qualified symbol. Original failed source/log/exit retained.

## Current original-F16 HCdown work

The exact current body and metadata are bound to the R654 image. W320x10240F16
is6553600bytes;X2048x10240F16 is41943040bytes. Grid5x64requests W64times and
X5times:629145600source operand bytes/operator. A64-token grid5x32requests
W32times andX5times:419430400bytes,one-third fewer. These are source requests,
not measured physical memory transactions or a predicted acceleration.

The older64x64/BK128 and160x64/BK128 tests remain negative. New packed LDS
keepsBK256/40stages/all81barriers-per-CTA and the original F16/K16/F32 contract,
with a packed32 control to separate token reuse. [R680 actual complete GPU
test](HC-DOWN-PACKED-R680.md) now closes this proposal:all numerical checks pass,
but native/wide latency+6.089417%and matched/wide+5.137672%;privateOFF. No model
caller or unchanged retry follows. The broader PP/AR goal remains open.

[Every family row](CURRENT-PHASE-COSTS-R678-FAMILIES.csv).
[Every kernel row](CURRENT-PHASE-COSTS-R678-KERNELS.csv).
