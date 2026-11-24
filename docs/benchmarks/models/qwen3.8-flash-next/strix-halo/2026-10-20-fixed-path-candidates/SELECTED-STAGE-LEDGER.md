<!-- SPDX-License-Identifier: MIT -->
# Selected numerical-stage and logical-weight ledger

The selected normal binary has real phase/shape specialization: large stacked
Q8 decode projections use two waves per CTA, HC down uses16 and HC up/mix uses8.
The full128K same-module profile places attention/indexer second among
numerical prefill stages at128K, while it is sixth at2K. The separately retained
R267 regions place it first at the observed192K..256K depths. File readiness is a
separate host dependency and cannot be folded into these kernel sums.

This is a saved-data analysis, not a new GPU run, performance promotion or
bandwidth ceiling. The complete optimization objective and all16proposal
families remain open; R226 has since closed separately without policy promotion.

## Current-normal decode

Source: R224 normal R223 separate2K/TG1trace. Its one complete model step is
derived from48router calls/48layers and corroborated by48stacked Q8 calls,
97HCdown/up calls and one vocabulary call. Requested output length is not used
as the token divisor. All327original non-MTP Q8 tensor descriptors partition
exactly once; their native stacked callers, grids, wave counts and GPU durations
reconcile exactly to the Q8 stage totals. F16HC is a separate weight subset.

| Operator | Stored format | Calls/step | Waves/CTA | GPU sum ms | Original weight payload MB | Logical payload GB/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ssm-input-stack | Q8_0 | 36 | 2 | 6.934543 | 1604.321 | 231.352 |
| attention-input-stack | Q8_0 | 12 | 2 | 1.881232 | 434.504 | 230.968 |
| output-shared-down-ple-value | Q8_0 | 97 | 1 | 4.200613 | 892.682 | 212.512 |
| shared-gate-up-pair | Q8_0 | 48 | 1 | 0.889021 | 167.117 | 187.978 |
| ple-key | Q8_0 | 1 | 1 | 0.141557 | 27.853 | 196.760 |
| indexer-q | Q8_0 | 12 | 1 | 0.097799 | 16.712 | 170.878 |
| indexer-k | Q8_0 | 12 | 1 | 0.055679 | 4.178 | 75.036 |
| vocabulary | Q8_0, lossless planar head | 1 | 1 | 2.872927 | 675.430 | 235.102 |
| HC down | F16 / F32 accumulation | 97 | 16 | 2.969323 | 635.699 | 214.089 |
| HC up+mix | F16 / F32 accumulation | 97 | 8 | 3.212442 | 635.699 | 197.887 |

“Waves/CTA” is the workgroup geometry, not total GPU participation. Thousands
of CTAs may execute. The vocabulary's235.102GB/s is a same-run **logical weight
payload rate**, not measured DRAM bytes, a hardware peak or evidence that37AR
is impossible. Other rows exclude activation, injection/output and cache-replay
traffic; tensor widths alone cannot establish saturation or veto another
algorithm. These measurements do not justify changing precision.

The stacked Q8 shapes already use the admitted exact K-cooperative variant;
proposing two-wave K cooperation again would repeat existing work. Remaining
proposals must target a distinct representation/delivery/instruction deficit
and retain the original Q8 dot/scale/FMA order. HC covers97down and97up matrices,
not48: counting only one of attention/FFN would halve the byte estimate and
create a false low-bandwidth diagnosis. Shared gate/up combines96stored Q8
matrices into48kernel calls and must be priced as both matrices.

## Full128K numerical attribution

This uses the retained R222 R220 candidate profile, whose complete numerical
module is byte-identical to the later normal R223. Its host selector differs:
these are **same-module numerical-stage times**, not a current-normal128K
throughput measurement or the cause of another pass's host readiness stalls.
All64point sums and the complete symbol ledger reconcile to the frozen review;
no observed family is unclassified.

| Prefix | Total GPU kernels ms | Routed ms | HC ms | Dense F16-compute ms | Attention/indexer ms | GDN ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 1251.028 | 391.404 | 322.066 | 307.676 | 44.061 | 123.192 |
| 8K | 1366.637 | 392.692 | 322.923 | 308.114 | 153.287 | 123.948 |
| 16K | 1397.605 | 385.264 | 322.519 | 308.680 | 190.985 | 124.182 |
| 32K | 1421.867 | 381.883 | 322.185 | 307.826 | 221.939 | 122.740 |
| 64K | 1458.773 | 379.684 | 322.034 | 307.285 | 261.839 | 122.834 |
| 96K | 1490.560 | 376.221 | 322.611 | 305.394 | 300.062 | 121.312 |
| 128K | 1532.765 | 380.964 | 320.866 | 308.682 | 334.284 | 122.842 |

Attention/indexer grows 44.061to
334.284ms. Its+290.222ms,
plus the signed deltas of every other named family, exactly closes the total
+281.738ms2K→128Knumerical increase. Its increase exceeds the total
because some other families become slightly faster in this retained pass.
That is a measured depth-dependent effect, not proof that attention is the
whole end-to-end slowdown. P07must be ranked at long context; P01dense
projections, P05HC and R02readiness remain distinct substantial costs.

At128K the selected attention/indexer cost splits into:

| Selected operator | GPU ms | Numerical inputs/output |
| --- | ---: | --- |
| Residual-WMMA attention | 217.259240 | F32query/gate, F16K/V, F32output |
| Indexer scores | 85.429922 | F32queries, F16pooled keys, F32scores |
| Exact top-k mask | 31.285492 | F32score bits, uint32mask |
Pooling, RoPE and key storage add0.308873ms. All six operators close the attention/indexer row exactly.

The indexer's Q8 projection weights must not be confused with the selection
operands above. Repacking fields with a union does not change the mathematical
type expected by these kernels. A faster scorer must preserve the four-head
F32FMA/reduction tree, non-negative clamping, exact ranking and lowest-index
ties; a different dot precision needs its own numerical contract. The existing
scorer already reuses each F16key across four heads, so key reuse alone is not
a missing feature. Native AR/few-row and PP512-query tiles require independent
eligibility and measurement.

## Native-module diagnostic extension through256K — October24

Eight saved R267 native regions extend the same numerical-module census to
256K. These are instrumented PP2048 regions at2K,8K,64K,128K,192K,224K,
244K and256K; no unobserved point is interpolated. Their13,236 raw GPU
dispatches independently regroup to the saved reviewer counts and every
per-symbol duration. All56 original artifact hashes reverify, including
the exact local inputs omitted as duplicate staged executables. The complete
native HIP module matches selected R223 and both R293 numerical modules.
R267's original reviewer exit1 remains recorded; its separate priority-label
CPU replay exits0. No historical failure or throughput result is rewritten.

| Prefix | GPU kernel sum ms | Routed ms | HC ms | Dense F16-compute ms | Attention/indexer ms | Reader dependency wait ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 1240.225 | 387.210 | 321.840 | 304.163 | 43.361 | 1074.289 |
| 8K | 1351.007 | 387.418 | 321.592 | 304.634 | 150.615 | 1179.779 |
| 64K | 1453.224 | 379.040 | 321.511 | 304.576 | 260.917 | 803.067 |
| 128K | 1532.896 | 381.137 | 321.722 | 307.156 | 334.879 | 199.347 |
| 192K | 1587.302 | 380.011 | 324.542 | 306.928 | 388.236 | 1133.182 |
| 224K | 1614.475 | 379.850 | 322.427 | 307.167 | 417.686 | 630.281 |
| 244K | 1637.763 | 382.079 | 322.811 | 307.039 | 438.114 | 368.719 |
| 256K | 1649.595 | 381.985 | 322.697 | 307.887 | 448.898 | 446.965 |

The reader column is a measured host dependency in the same pass. It is
neither part of the kernel sum nor a physical-I/O byte measurement; its
overlap with the device timeline was bounded separately by the original
review. The variable host wait and the growth of numerical work are distinct.

| Prefix | Residual-WMMA attention ms | Indexer scores ms | Exact top-k mask ms | Pool/RoPE/store ms |
| ---: | ---: | ---: | ---: | ---: |
| 2K | 43.201 | 0.000 | 0.000 | 0.160 |
| 8K | 126.361 | 21.842 | 2.105 | 0.306 |
| 64K | 196.723 | 51.045 | 12.843 | 0.306 |
| 128K | 217.104 | 85.417 | 32.047 | 0.311 |
| 192K | 217.394 | 118.882 | 51.634 | 0.326 |
| 224K | 218.053 | 135.647 | 63.660 | 0.327 |
| 244K | 219.214 | 145.980 | 72.595 | 0.325 |
| 256K | 217.187 | 151.947 | 79.439 | 0.325 |

The attention/indexer increase is405.536920ms; all other signed family
deltas sum to3.833147ms. Together they exactly close the observed
409.370067ms2K-to256K kernel increase. At the observed192K,224K,
244K and256K regions this family is the largest GPU stage. Between128K and
256K the residual-WMMA portion is nearly constant, while scores and exact
mask selection grow. At256K the two indexer operators total231.385670ms,
exceeding the217.187274ms attention calculation. This identifies a P07
long-context boundary worth addressing; it does not establish a generic
fallback after8K, a memory-bandwidth ceiling or a new token/s gain.

The existing paired-query scorer improves its qualified short component
shapes but loses at128K; its current envelope must not be extended on the
basis of this table. The prepared F32-register carry alternative still lacks
component timing/qualification. A subsequent P07 variant must retain native
F32 reduction, exact top-k/ties and masks, and account for full score+mark
latency at the long contexts. Dense projections, HC and routed stages remain
substantial costs. R293 continues the separate R02 readiness comparison;
this saved-data analysis changes neither its frozen scope nor any default.

No physical byte counter, occupancy measurement or hardware ceiling is
derived here. Family ordering is measured interval cost, not a bandwidth
verdict. Six missing/duplicate/altered-interval/symbol/unknown-family controls
are rejected. Full13-family sums close at all eight regions.
[Every stage row](SELECTED-STAGE-LEDGER-256K.csv).
[Trace/hash/closure and analysis checks](../../../../../development/validation/qwen-selected-stage-ledger-256k-2026-10-24.json).

## Native dispatch boundaries through256K — October24

The saved native trace does not show a generic fallback after8K. At every
observed sparse frontier, the same score kernel (trace ID151) and mark kernel
(ID150) execute48times each. Their workgroups and resource signatures are
unchanged. All12 attention calls per region remain residual WMMA. Trace IDs
identify this capture only; the numerical-module hash binds the comparison.

| Prefix | Selected attention | Score calls | Mark calls | Score ms | Mark ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2K | dense WMMA | 0 | 0 | 0.000 | 0.000 |
| 8K | sparse WMMA | 48 | 48 | 21.842 | 2.105 |
| 64K | sparse WMMA | 48 | 48 | 51.045 | 12.843 |
| 128K | sparse WMMA, late V | 48 | 48 | 85.417 | 32.047 |
| 192K | sparse WMMA, late V | 48 | 48 | 118.882 | 51.634 |
| 224K | sparse WMMA, late V | 48 | 48 | 135.647 | 63.660 |
| 244K | sparse WMMA, late V | 48 | 48 | 145.980 | 72.595 |
| 256K | sparse WMMA, late V | 48 | 48 | 151.947 | 79.439 |

The native C17 route already selects late-V attention when the starting
position is at least65536. With PP2048 this begins at the66K frontier; the
64K and128K observations straddle that source predicate. Inside the same mark
kernel, windowed histogram placement starts at4096 complete pooled blocks:
only the last row of the16K chunk reaches it, and all rows reach it at18K.
These are derived source boundaries, not measured branch frequencies. The
frequency of clipped-window fallback, refinement and partial ties remains
unobserved. Existing vectorized histograms, bounded LDS candidate refinement
and the whole-word tie fast path must not be proposed as missing features.

The score launch remains capacity-sized:512 query CTAs by257 key CTAs, with
256threads per CTA. The raw trace grid is131072 by257 workitems; treating its
first dimension as CTA count would overstate participation256fold. The mark
grid has512CTAs. At2K the caller bypasses sparse selection entirely. For
later chunks, only complete causal keys are scored; inactive key CTAs return.
A separate prefill-only grid-bound experiment could remove empty CTAs while
preserving score strides and captured-decode capacity. That is an unmeasured
axis, not the existing paired/carry comparison and not a claimed long-context
remedy. The current private paired scorer is qualified only for8K..32K and
is not selected in this native trace or the R293 pair.

[All128 source-derived geometry rows](SELECTED-DISPATCH-SOURCE-GEOMETRY-256K.csv)
are labelled separately from the eight measured regions. Logical query/key
pairs and early-return CTA counts are not physical memory traffic or measured
occupancy. Six altered-grid/resource/identity/fallback controls reject. All
13,236 intervals still reconcile to the saved independent review, and the
entire native indexer image matches the selected numerical module. No GPU
run, model request, precision change or product-default change occurs.

[Source hashes, actual grid/resource signatures and checks](../../../../../development/validation/qwen-selected-dispatch-boundaries-256k-2026-10-24.json).

## Qualified resource metadata

These resources are joined by exact observed demangled symbol to the hashed
qualified module/body/ABI manifest; differing same-named bodies are rejected.
The entire numerical module matches selected normal R223. Zero private bytes
and zero reported spills in these hot entries do not prove good occupancy;
VGPR/LDS counts alone do not establish the performance cause.

| Source trace | Hot operation | GPU ms | VGPR | Static LDS bytes | Private bytes | Reported VGPR/SGPR spills |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| normal2K | largest dense F16-compute projection | 154.209 | 220 | 49152 | 0 | 0/0 |
| normal2K | HC down/SiLU | 86.853 | 138 | 50688 | 0 | 0/0 |
| normal2K | HC normalized-view mix | 43.954 | 256 | 24576 | 0 | 0/0 |
| same-module128K | sparse residual-WMMA attention | 217.259 | 223 | 29744 | 0 | 0/0 |
| same-module128K | indexer scores | 85.430 | 115 | 0 | 0 | 0/0 |
| same-module128K | indexer top-k mark | 31.285 | 45 | 17456 | 0 | 0/0 |

The largest normal dense entry uses220VGPR/49,152LDSbytes; the128KWMMA entry
uses223VGPR/29,744LDSbytes. The score entry uses115VGPR and no LDS. These are
static resource facts for reached entries, not measured occupancy, complete ISA
instruction audits or evidence that changing a tile will improve latency.


## Qualification boundaries

- Current normal bench SHA256 `87c4a1ac888a8002d14333abc3b198090e8c62d3e3a5b4c90370c726f9f8fd9e`.
- Shared HIP module SHA256 `dd022dc38b5a05980b7189b0ef84f4169c614f7ac19a3c83a8f527d3b1a38168`.
- R224 decode trace SHA256 `b9dc10c1e53bc528fb354add44d426c61e1a90d33b1f5d8e56032007d7e358c0`.
- R222 full128K trace SHA256 `7e04c1ed9cf9e70e8f587b713eae39f0478a243a6f823ce0042b9f620e200f85`.
- Original inventory SHA256 `ce74537640dadb356db354957d180db43d745b9b756d7afcc2a90675a43277bb`.
- Original metadata SHA256 `d536904a508ba32bab46c137e02e4e8312f50ccb1955150c91c3a8ebe76a0579`.

No model payload/hash, remote workload, installation, cache policy, numerical
body or product default changed. An initial analysis used an incorrect family
label and exited1; it is retained, corrected and rerun with exact stage closure.
No zeros or partial results from that failure are accepted. The two source
profiles remain separately scoped and are not pooled into a throughput claim.

[Decode ledger CSV](SELECTED-STAGE-LEDGER-decode.csv), [all64depths CSV](SELECTED-STAGE-LEDGER-prefill128k.csv),
[portable proof](../../../../../development/validation/qwen-selected-stage-ledger-2026-10-22.json).

![Selected numerical stage cost](SELECTED-STAGE-LEDGER.svg)
