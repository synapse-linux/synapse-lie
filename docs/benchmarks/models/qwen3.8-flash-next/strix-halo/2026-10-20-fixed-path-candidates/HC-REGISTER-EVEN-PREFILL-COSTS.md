<!-- SPDX-License-Identifier: MIT -->
# Current original-source stage costs — October25

This CPU-only replay attributes the two R329 PP2048/TG1 diagnostic traces.
R326 normal IQ2-wide reader and numerical parent, original Qwen Q2, C1
AR/chunk2048/capacity262273/YaRN2/cache0. It is not TG128 throughput, a
long-context profile, physical traffic, achieved occupancy or a bandwidth ceiling.
Every dispatch is classified; each phase total closes to the frozen reviewer.

|Current native prefill role|Calls|Kernel ms|Share|
|---|---:|---:|---:|
|routed experts and preparation|288|383.769855|30.995%|
|HC projection and mixing|292|320.524117|25.887%|
|Q8-stored SSM input projection/convolution|36|153.658643|12.410%|
|GDN PLE recurrent state|257|122.227305|9.872%|
|other dense F16-compute projections|170|105.350778|8.509%|
|Q8-stored attention projections|12|46.541521|3.759%|
|attention and indexer|36|43.943746|3.549%|
|Q8 dense projection|72|42.707606|3.449%|
|Q8 activation quantization|25|5.575938|0.450%|
|normalization|6|4.621165|0.373%|
|Q8 vocabulary projection|1|3.061564|0.247%|
|expert router|48|2.855212|0.231%|
|activation and casts|4|1.352446|0.109%|
|expert combine and counts|49|0.801302|0.065%|
|embedding|1|0.604225|0.049%|
|runtime buffer operations|242|0.581824|0.047%|

The retained namespace-only grouping puts the HC normalized mixer in the
dense F16 family. This role-aware table moves it to HC, without changing or
discarding any duration. `DenseF16GEMMKernel` is an arithmetic family: the
reached SSM/attention variants have `kHalfWeights=false` and decode Q8_0
weights into F16 operands. They are not uncompressed-weight evidence.
Source flags are checked against the actual selected template signatures;
unknown names fail this replay. Original type counts are not time shares.

[All roles in both phases and arms](HC-REGISTER-EVEN-PREFILL-STAGES.csv);
[every kernel name, call count and duration](HC-REGISTER-EVEN-PREFILL-KERNELS.csv).
Use this retained stage ranking for the next existing P01/P02/P05 item.
No family-level completion, new variant admission or model quality follows.

Plan `9477775276f01b955ce0649872f1418c9541e32713f52fc9aa744c1ab283ac9d`.
Strong `6ee7c221a4e86baa86e2d1823020afadf80317423d426c757d88c6e0af85b822`.
Release `6eceb3b98311a0239332586bb2b548b23b0c52278a64595f7e9632237616183e`.
