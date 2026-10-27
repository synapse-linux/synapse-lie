<!-- SPDX-License-Identifier: MIT -->
# Current selected R482 prefill attribution — R486

CPU-only replay of the exact saved selected-arm R483 full8K diagnostic trace.
Original Qwen Q2,C1 AR/noMTP,chunk2048,capacity262273/YaRN2,RAM0/liveOFF/SSD0.
Four2048-token prefill chunks and exactly one diagnostic decode step are
independently separated by the real embed grids. All frozen phase/count/geometry
checks are reproduced before classification. Initial setup is counted separately.
This is not a new benchmark or sustained AR rate; canonical suffix PP/TG remains R483.

| Family | Calls across four chunks | Kernel ms | Prefill kernel share |
|---|---:|---:|---:|
| routed experts and preparation | 1152 | 1507.721898 | 29.346% |
| HC projection and mixing | 1168 | 1232.647559 | 23.992% |
| Q8-stored SSM input projection/convolution | 144 | 618.589972 | 12.040% |
| GDN PLE recurrent state | 1028 | 489.495808 | 9.527% |
| Attention WMMA | 48 | 377.018386 | 7.338% |
| Q8-stored generic dense projections | 344 | 335.924371 | 6.538% |
| Q8-stored attention projections | 48 | 184.772178 | 3.596% |
| Q8 dense projection | 324 | 179.206458 | 3.488% |
| F16-stored dense projections | 336 | 78.628166 | 1.530% |
| Indexer score and mark | 288 | 54.733843 | 1.065% |
| Q8 activation quantization | 100 | 21.067005 | 0.410% |
| normalization | 60 | 19.968762 | 0.389% |
| Q8 vocabulary projection | 4 | 12.314744 | 0.240% |
| expert router | 192 | 11.914800 | 0.232% |
| activation and casts | 16 | 5.420511 | 0.106% |
| expert combine and counts | 196 | 3.199522 | 0.062% |
| runtime buffer operations | 968 | 2.320913 | 0.045% |
| embedding | 4 | 1.780397 | 0.035% |
| Attention row storage and RoPE | 84 | 0.729095 | 0.014% |
| Attention key/value pooling | 48 | 0.340070 | 0.007% |

Every phase dispatch is classified; all kernel totals,interval unions,spans,
overlaps and gaps close exactly to the frozen reviewer. The role resolver parses
actual DenseF16 template flags,so Q8-stored weights decoded to native F16
operands are not relabelled as F16-stored model weights. The exact qualified
attention symbol and four-query indexer alias resolve explicitly. The20families
retain every duration. Routed experts take29.346%;the remainder is70.654%,
including Q8/F16 projections,state,attention and other operations,not all F32.

SSM is the largest single selected individual prefill kernel at618.590ms over
144calls;the selected per-chunk cost is about154.65ms. This justifies another
source-priced fixed-projection experiment alongside larger routed/HC families.
No physical DRAM traffic/ceiling or measured occupancy was collected. Original
R466 remains the sustained-AR attribution; this trace's one cold decode step
must not substitute for TG128.

[All phase intervals](CURRENT-PREFILL-R486-PHASES.csv),
[all roles and frontiers](CURRENT-PREFILL-R486-STAGES.csv),
[all full kernel names and geometry](CURRENT-PREFILL-R486-KERNELS.csv).
The selected binary SHA is`b824f3c4d4c43bd9942476f8cfd835c1fa1e1f3921b222f332667cdf7e45c1b1`.
Source R483 plan`09615edb4e645a5d92f2eca82b7bf5112861487552b0bddcb21dc9970a3d6cc9`,strong`37ae4836e2af30e3ecd398ff52006acda428dcd67b7e947f771eb61433ae7564`.
No GPU/model/hash/default or MTP action occurs in this replay.
