<!-- SPDX-License-Identifier: MIT -->
# Current original-source stage costs — October25

This CPU-only replay attributes the two R327 PP2048/TG1 diagnostic traces.
Current R310 source reader and native numerical parent, original Qwen Q2, C1
AR/chunk2048/capacity262273/YaRN2/cache0. It is not TG128 throughput, a
long-context profile, physical traffic, achieved occupancy or a bandwidth ceiling.
Every dispatch is classified; each phase total closes to the frozen reviewer.

|Current native prefill role|Calls|Kernel ms|Share|
|---|---:|---:|---:|
|routed experts and preparation|288|387.151226|31.160%|
|HC projection and mixing|292|320.874927|25.825%|
|Q8-stored SSM input projection/convolution|36|152.800011|12.298%|
|GDN PLE recurrent state|257|122.223325|9.837%|
|other dense F16-compute projections|170|106.250604|8.551%|
|Q8-stored attention projections|12|46.987287|3.782%|
|attention and indexer|36|43.819566|3.527%|
|Q8 dense projection|72|43.029940|3.463%|
|Q8 activation quantization|25|5.501221|0.443%|
|normalization|6|4.662525|0.375%|
|Q8 vocabulary projection|1|3.088205|0.249%|
|expert router|48|2.914285|0.235%|
|activation and casts|4|1.395006|0.112%|
|expert combine and counts|49|0.801620|0.065%|
|embedding|1|0.545666|0.044%|
|runtime buffer operations|242|0.435230|0.035%|

The retained namespace-only grouping puts the HC normalized mixer in the
dense F16 family. This role-aware table moves it to HC, without changing or
discarding any duration. `DenseF16GEMMKernel` is an arithmetic family: the
reached SSM/attention variants have `kHalfWeights=false` and decode Q8_0
weights into F16 operands. They are not uncompressed-weight evidence.
Source flags are checked against the actual selected template signatures;
unknown names fail this replay. Original type counts are not time shares.

[All roles in both phases and arms](NORMAL-PREFILL-STAGES.csv);
[every kernel name, call count and duration](NORMAL-PREFILL-KERNELS.csv).
Use this retained stage ranking for the next existing P01/P02/P05 item.
No family-level completion, new variant admission or model quality follows.

Plan `ecb4c87a3077bb4f495fc359b1849c2a68ed2014acbaaf0d6f4dc8836573fe69`.
Strong `684c456617fb6e23d25fd326df57e34bb350076d776ef4cf18bbed84fcdc3ad9`.
Release `a3b8d39be44bb66643bb92e0dcd5489b71dbd3e268958e53900f811f0fe702fa`.
