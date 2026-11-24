<!-- SPDX-License-Identifier: MIT -->
# R647 SSM intake: current caller, byte price and prior trials

CPU/static/source audit only. No new GPU request, kernel implementation,
runtime change or speed claim. The active HC-panel full-context comparison
remains the current workload; this audit is within existing P01/P05.

The actual R647 native profile reaches the original-Q8 SSM input projection
36times per2048chunk. It is M16384/K2560,not an original-F16 weight matrix.
Stored Q8 codes/scales reconstruct the existing F16 operands;accumulation and
four-tap convolution are F32. Current code/image bytes bind to the accepted
SSM LDS-colour instance:211usedVGPR,49152LDS,no scratch/spills,wave32,
block256,12arguments/160bytes. The248reserved descriptor count is bound
historical metadata,not a new occupancy or hardware-bandwidth measurement.

One matrix is44564480bytes;16token tiles request713031680weightbytes.
Activation footprint10485760bytes is requested across64feature tiles:
671088640logicalbytes. These are source requests,not physical DRAM traffic.
Prepared F16 would add3019898880bytes for36matrices while retaining originals.

| Existing trial | Actual retained result | Consequence for next work |
|---|---|---|
| R57 exact expanded-F16 operand | +18.219180% complete-operator latency,0/6 improving pairs | No unchanged expansion retry;raw payload was explicitly retired,so no present full-array replay is claimed |
| R106 planar Q8 | +2.455% latency,order interaction | Original codes/scales preserved;does not qualify a new current-buffer layout |
| R608 current-buffer128x128 | +80.208190% latency,0/6 improving pairs | Extra activation requests are charged;lower usedVGPR alone did not help |
| R616 current-buffer token256 | +7.569564% latency,0/6 improving pairs | Wider token reuse is already tested;not an unimplemented suggestion |
| R140 group4 grid traversal | Mixed model cells;positive4K/8K cells only2/4 positive pairs | Not reproducible on that older parent;no old timing promoted as current |
| R441 K16 source-lifetime change | Same allocation and WMMA register operands;extra scheduling packets | Compiler hypothesis did not materialize;no unchanged GPU retry |
| R578 buffer addressing/R621 LDS colour | Component positives with subsequent model/delivery qualification | Already integrated in current R627;do not count them as missing new work |

An eventual group-traversal re-audit would be a different current-parent
experiment,not promotion of R140. It must retain current Q8 buffer loads,
K32LDS colour,all original arithmetic and the complete operator. The old
group4shader's416byte kernarg differs from today's160byte caller. A fixed
2048-row private grid could avoid a runtime gridDim operand,but this is only
a source hypothesis:exact coverage/ABI/compiler/numerical/timing gates are
still missing. It is not implemented or scheduled by this record.

No F32-to-F16 narrowing,requantization,model mutation or new allocation is
authorized by a static resource estimate. Historical negatives constrain
their own parent/mechanism;they are not permanent algorithm vetoes. Select
a distinct mechanism only after the current benchmark decision and its
own compiled change is demonstrated. No future GPU grant.

[Current stage attribution](HC-UP-PANEL-MODEL256K-R647-STAGES.md).
[Historical group4 evidence](SSM-GRID-ORDER.md).
[Historical smaller tile](SSM-Q8-TILE128-COMPONENT-R608.md).
