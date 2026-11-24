<!-- SPDX-License-Identifier: MIT -->
# HC-down larger operand reuse — R496 private preparation

No GPU execution,speed claim,normal/model selection or MTP change. Current
selected-R482 full8K trace has348.332584ms/384HC-down calls,6.779808%of prefill;
all11HCsymbols total1,232.647559ms. Rehash the R493intake and use only full
prefill rows. No new profile and no sum of cumulative/chunk/cold-decode rows.

The source/caller intake confirms original F16weights320x10240,F16input2048x10240,
F32activated and existing RN-half outputs2048x320,scale0.25/SiLU. The current
Q8normalized-view path already omits materialized normalized F32 and reuses
the half arena only after down's last reader. MoEdeferred normalization is
separate. The low-rank half output feeds original F16up/mix;F32publication/
observers and error paths remain. No broad assertion that all intermediate
buffers can disappear:the half-only trial R374 lost at every2K..8K cell,and
current-view parallel publication R436 was inconclusive/negative. Preserve
both outputs,ordered stream ownership and C17validation instead of retrying.

The new hypothesis raises reuse per original operand load. Its160feature/
64token output tile has two feature waves,four token waves and five row
fragments per wave. K128allows its LDS budget;the exact fixed64x32/K128control
separates that budget adjustment from output reuse. Both reuse the original
body,two alternating ascending K16chains,F32rounding anchors,SiLU and half
publication. All32-byte/four-pointer ABIs remain;no dtype/representation change.

| Role | Feature x token tile | BK | Grid | Logical W MiB | Logical X MiB | VGPR | LDS bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| selected | 64x32 | 256 | 5x64 | 400 | 200 | 138 | 50688 |
| matched | 64x32 | 128 | 5x64 | 400 | 200 | 97 | 26112 |
| reuse | 160x64 | 128 | 2x32 | 200 | 80 | 201 | 60928 |

Logical Wreads halve and Xreads fall60%;total logical operand loads fall
53.3333%. These are source-address counts,**not physical DRAM traffic** or a
promised speedup. Per-CTAoutput work grows5x and the grid shrinks320to64CTAs.
K-stage count grows40to80 versus selected,and source barrier encounters81to161
per CTA;both are unchanged versus the matchedK128control. Across the complete
operator,the smaller grid reduces source CTA-barrier encounters25,920to10,304
(matched51,520). All arms still perform1,638,400wave WMMAoperations. These are
logical execution counts,not measured synchronization stalls or issued counters. VGPR138to201 and larger LDS
may offset reuse. No occupancy or physical bandwidth ceiling is measured.

The old32x64balanced tile and64x64/K128token tile were slower;this is a
distinct160feature reuse mechanism with WTM80/WTN16,not an unchanged retry.
The selected fixed kernel is recompiled and embedded byte-identically with
all metadata. The one co-resident module contains selected plus two private
functions;all have zero scratch/VGPR/SGPRspills and actual256thread launches.
Generic/native algorithms and the normal R482module/archive remain unchanged.

Integer ownership proves every staged chunk and every output exactly once,
aligned in-bounds source spans and identical K16 chains over K10240;four invalid
geometries are rejected. Five focused CPUtests pass,including actual included
four-argument entry/geometry,borrowed-span and non2048 refusals,error propagation
and normal/untraced ASan/UBSan/LSan with leaks enabled. The initial host-test
misleading-indentation build exit1is retained;test formatting alone was fixed,
without disabling warnings or changing device code. GPU-masked build,2jobs/
nice10,CPU81.500Cunder98C.

Remaining:full original-format arrays/FP64,zero/sparse/asymmetric banks,actual
graph functions/arguments/grids and loaded-image proof. Qualify all three
comparisons against selected and stage-matched controls with equal conditioning
and every warm/slow pair,then exact independent replay/owned closure. Actual
new variants admit only2048rows;fallback tests must be labelled separately.
Only favorable qualified operators proceed to the shared modelcaller and
canonical C1 PP2048/chunk2048/TG128 tests. No2300PP/37AR achievement is claimed.

[Types,source/ISA/resources,coverage and explicit remaining gates](../../../../../development/validation/qwen-hc-down-reuse-preparation-2026-10-28.json).
