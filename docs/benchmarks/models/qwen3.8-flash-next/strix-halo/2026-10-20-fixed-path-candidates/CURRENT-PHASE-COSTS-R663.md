<!-- SPDX-License-Identifier: MIT -->
# R663: current original-Q2 phase costs from the closed R662 traces

All194 kernel rows/58 family rows across both arms and preparation,prefill,
decode are accounted for;zero unknown duration. Exact raw CSV hashes,phase
counts and interval totals match the frozen R662 reviewer. This analysis
creates no GPU request and does not replace unprofiled model PP/TG.

The current OFF parent is the selected R654 numerical implementation inside
the private R661 comparison executable,with equal module residency. Normal
HC and SSM are retained. The SSM single kernel is largest at150.963202ms per
2048-token chunk,36calls,11.833% of summed prefill kernel time. Routed work
as a family remains29.431%;this is not evidence that all Q2-labelled model
work uses Q2 storage. Q8/small dense plus HC dominate the observed decode.
Only one diagnostic decode step per profile is observed;48 routers and48
expert-combine calls independently agree with36GDN+12attention layers. Do
not divide by the unprofiled TG128 request count or claim a stable decode rate.

## Prefill per2048-token chunk

| Family | ms | Kernel-time share | Calls |
|---|---:|---:|---:|
| routed experts and preparation | 375.447917 | 29.431% | 288 |
| dense Q8/F16 matrix projection | 305.219813 | 23.926% | 218 |
| HC projection and mixing | 301.016537 | 23.597% | 292 |
| GDN and PLE recurrent state | 122.200486 | 9.579% | 257 |
| attention and indexer | 107.891882 | 8.458% | 117 |
| Q8 and small dense projection | 47.752687 | 3.743% | 82 |
| Q8 activation quantization | 5.244721 | 0.411% | 25 |
| normalization | 4.938580 | 0.387% | 15 |
| expert router | 2.900235 | 0.227% | 48 |
| activation and casts | 1.345965 | 0.106% | 4 |
| expert counts and combine | 0.800929 | 0.063% | 49 |
| embedding | 0.475498 | 0.037% | 1 |
| runtime buffer operations | 0.439586 | 0.034% | 242 |

## Decode per diagnostic step

| Family | ms | Kernel-time share | Calls |
|---|---:|---:|---:|
| Q8 and small dense projection | 18.897016 | 55.210% | 303 |
| HC projection and mixing | 7.034259 | 20.552% | 290 |
| routed experts and preparation | 4.797554 | 14.017% | 96 |
| GDN and PLE recurrent state | 1.218565 | 3.560% | 149 |
| attention and indexer | 1.168571 | 3.414% | 96 |
| Q8 activation quantization | 0.443781 | 1.297% | 314 |
| expert router | 0.284035 | 0.830% | 48 |
| expert counts and combine | 0.154158 | 0.450% | 48 |
| activation and casts | 0.120873 | 0.353% | 109 |
| normalization | 0.093759 | 0.274% | 18 |
| runtime buffer operations | 0.008320 | 0.024% | 1 |
| embedding | 0.006360 | 0.019% | 1 |

## Source-priced SSM target and remaining limits

Actual M16384/K2560/N2048,Q8_0 blocks32elements/34bytes;weights44,564,480bytes,
F16 inputs10,485,760bytes. The native grid issues713,031,680 source weight
bytes and671,088,640 source activation bytes per complete operator through
CTA reuse. These are source requests,not physical DRAM transactions. F32
coefficients occupy163,840bytes;convolved output83,886,080bytes. Full QKV
allocation134,217,728bytes is not its conditional store traffic. No measured
traffic/ceiling or bandwidth-bound verdict is available;do not use these
source requests as a physical bandwidth limit. Other families are not fully
byte-priced here and are not ranked by an invented byte estimate.

The old classifier initially rejected the newly included HC preparation
kernel. Its exit1 and source remain;the exact frozen HC pack identity now
has its own preparation row. No trace row is discarded or assigned to Other.
Normal artifacts and MTP state remain unchanged.

[All families,both arms and phases](CURRENT-PHASE-COSTS-R663-FAMILIES.csv).
[Every kernel identity and phase](CURRENT-PHASE-COSTS-R663-KERNELS.csv).
[Following concrete SSM test](SSM-K32-LOOP-COMPONENT-R665.md).
