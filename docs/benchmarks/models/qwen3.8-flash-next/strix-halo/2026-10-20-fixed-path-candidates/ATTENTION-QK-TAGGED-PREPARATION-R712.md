<!-- SPDX-License-Identifier: MIT -->
# R712: lossless compact-mask query tags for QK pruning

This distinct private candidate addresses the per-key-tile probes in R710/R711.
The native ordered selection list already stores one32-bit word per block ID.
The supported ratio4/context<=256K geometry needs16 ID bits. Four unused high
bits now record which actual queries see any key of that block. It is integer
metadata, not model compression, requantization or a new KV representation.

During compact-list emission each nonempty source word reloads its four query
mask words once, applies each row's causal/tail clipping and encodes flags as
selected bits are emitted in their original order. This adds word-level reads;
it does not claim the mask information is free. The normal union scan is
unchanged. No per-key-tile global mask producer or extra shared array remains.
Gather decodes exactly the original IDs and ORs their flags. Three row tiles
cover query pairs(0,1),(1,2),(2,3); only wholly masked QK products are bypassed.
Score stores publish zeros; softmax/PV including nonfinite/zero multiplication,
K/V source/reuse/order, early/late prefetch and all seven barriers stay native.

Wider selections retain the original bitmap and unconditionally execute QK.
This semantic fallback is not a fitted context threshold. Partial lists,
query groups, incomplete tails and last-only ownership use the shared C17
view-plan owner. The private enqueue reuses the existing entry body with a
distinct kernel symbol; no production model/server selector is connected.

Six focused CTests pass in normal and ASan/UBSan/LeakSanitizer modes. Per mode,
434384 word checks independently enumerate physical keys;1595155 ordered-list/
flag checks include every16-bit ID x16 possible query flags;410343 row-tile
checks cover compact and wide fallback cases. The entry recorder verifies120
actual calls/27 refusals per mode and preserves ten arguments/stream/error
codes. Shared C17 geometry/ownership tests also pass. All GPU visibility is
masked during these tests; CPU limit98 C.

| Resource | Early native | Early tagged | Late native | Late tagged |
|---|---:|---:|---:|---:|
| VGPR |231|219|223|215|
| SGPR |41|46|41|46|
| LDS bytes |29744|29744|29744|29744|
| Scratch/spills |0|0|0|0|
| Barriers |7|7|7|7|

All seven complete native functions/full metadata match selected R654 exactly.
Both private functions retain wave32,256 threads,328-byte kernarg/ten explicit
arguments. Actual branch decoding verifies exactly eight QK WMMA and16 LDS128
fragment reads inside the gate, all six PV WMMA and seven barriers outside;
48 mutated machine controls fail. This is static machine evidence, not measured
occupancy, dynamic skipped work or a speedup. Resources do not predict latency.

R713 is the separate actual full-array/FP64/graph/image/operator GPU gate.
This preparation itself supplies no GPU numerical result, model PP/TG or task
quality claim. Normal R654 remains selected and MTP optimization remains paused.
