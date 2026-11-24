<!-- SPDX-License-Identifier: MIT -->
# Current fixed-family parameter census — R451, read-only

No new kernel, build, model run, profile or speed result. This audit binds the
current R420 captured binary and three fully closed R421 traces through R432's
reconciled stage table. Read only35retained native modules/1240kernel metadata
records. Each of the twelve highest-cost8K symbols binds one full module.
R450's live comparison remains untouched; results below are retained diagnostic
kernel milliseconds for the final2048-token chunk, not fresh model throughput.

| Current family/symbol | 8K ms | Explicit/hidden arguments | Kernarg bytes | VGPR | LDS bytes |
|---|---:|---:|---:|---:|---:|
| Q8 SSM projection/convolution | 153.248 | 12/0 | 160 | 220 | 49152 |
| Routed Q2 scaled-half down | 150.169 | 12/0 | 96 | 96 | 18560 |
| Early IQ2 feature-wide128 | 128.973 | 12/0 | 96 | 232 | 34944 |
| Attention WMMA | 127.465 | 10/13 | 328 | 231 | 29744 |
| HC down/SiLU | 87.247 | 10/0 | 60 | 138 | 50688 |
| HC MoE register-even | 76.399 | 16/0 | 112 | 91 | 20992 |
| Generic Q8 dense projection | 69.189 | 12/0 | 160 | 221 | 49152 |
| HC Q8 normalized-view producer | 54.793 | 12/0 | 88 | 73 | 20992 |

All twelve symbols, shapes, counts,16K/256K costs and resources remain in the
[CSV](FIXED-FAMILY-PARAMETER-CENSUS-R451.csv). A missing later-context cell denotes
another selected symbol, not zero work. HC is307.937ms as a complete family at8K;
the down/SiLU row is only one part. No register/LDS value is measured occupancy,
physical DRAM traffic or a measured machine bandwidth ceiling.

Parameter counts must separate explicit caller fields from implicit runtime ABI.
For example, attention has ten explicit arguments ending at byte68 and thirteen
hidden fields in a328-byte frame. HC mixed projection has nine explicit fields,
not22caller parameters. SSM's160-byte frame includes a72-byte by-value object;
resolve which fields are live/fixed at the exact caller and which ISA argument
loads execute before proposing to remove them. Frame size alone is not latency.

The historical BK128/one-buffer HC candidate was already fully tested:26,112LDS,
97VGPR and22.279%slower than BK256/one-buffer. It is distinct from the still older
two-buffer trial. Resource reduction did not qualify speed; do not repeat this
unchanged instance. Its complete negative receipt/source remains retained.

The final CPU replay rejects missing or non-unique bindings and separates the
explicit/hidden ABI fields reproducibly; exit0, peak79.125C under98C.

Next: inspect actual caller-fixed shape/stride/output fields and actual ISA reads
in the priced current SSM/HC paths. Only a distinct source
hypothesis may proceed through ISA, full numerics/operator and model gates.
No source/normal-default/precision/algorithm/MTP change or future GPU grant.

[Structured read-only evidence](../../../../../development/validation/qwen-fixed-family-parameter-census-2026-10-27.json).
