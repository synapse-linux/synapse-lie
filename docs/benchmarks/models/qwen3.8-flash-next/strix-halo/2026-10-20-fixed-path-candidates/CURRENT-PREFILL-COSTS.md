<!-- SPDX-License-Identifier: MIT -->
# Current original-source stage costs — October24

This CPU-only replay attributes the two R322 PP2048/TG1 diagnostic traces.
Current R310 source reader and native numerical parent, original Qwen Q2, C1
AR/chunk2048/capacity262273/YaRN2/cache0. It is not TG128 throughput, a
long-context profile, physical traffic, achieved occupancy or a bandwidth ceiling.
Every dispatch is classified; each phase total closes to the frozen reviewer.

|Current native prefill role|Calls|Kernel ms|Share|
|---|---:|---:|---:|
|routed experts and preparation|288|386.656389|31.194%|
|HC projection and mixing|292|321.647079|25.950%|
|Q8-stored SSM input projection/convolution|36|153.598927|12.392%|
|GDN PLE recurrent state|257|122.019137|9.844%|
|other dense F16-compute projections|170|102.635220|8.280%|
|Q8-stored attention projections|12|47.108921|3.801%|
|attention and indexer|36|43.848844|3.538%|
|Q8 dense projection|72|42.562793|3.434%|
|Q8 activation quantization|25|5.519616|0.445%|
|normalization|6|4.611043|0.372%|
|Q8 vocabulary projection|1|3.087321|0.249%|
|expert router|48|3.001680|0.242%|
|activation and casts|4|1.371645|0.111%|
|expert combine and counts|49|0.803059|0.065%|
|embedding|1|0.583825|0.047%|
|runtime buffer operations|242|0.451671|0.036%|

The retained namespace-only grouping puts the HC normalized mixer in the
dense F16 family. This role-aware table moves it to HC, without changing or
discarding any duration. `DenseF16GEMMKernel` is an arithmetic family: the
reached SSM/attention variants have `kHalfWeights=false` and decode Q8_0
weights into F16 operands. They are not uncompressed-weight evidence.
Source flags are checked against the actual selected template signatures;
unknown names fail this replay. Original type counts are not time shares.

[All roles in both phases and arms](CURRENT-PREFILL-STAGES.csv);
[every kernel name, call count and duration](CURRENT-PREFILL-KERNELS.csv).
Use this retained stage ranking for the next existing P01/P02/P05 item.
No family-level completion, new variant admission or model quality follows.

Plan `a86e46aafa9f4c4079ac9c14efe39e5e2768c7cee531a776a98a17a5a2c4a987`.
Strong `2a75b0390b25809b14c18f8b09aa50fc679a7d639f99ba598f3ccb586399c030`.
Release `6efec027175469ca54c710f37dba1c6fa67d3208773d568b21af6056a6db1a9b`.
