<!-- SPDX-License-Identifier: MIT -->
# Current original-source stage costs — October25

This CPU-only replay attributes the two R335 PP2048/TG1 diagnostic traces.
R326 control versus R334 normal HC default, original Qwen Q2, C1
AR/chunk2048/capacity262273/YaRN2/cache0. It is not TG128 throughput, a
long-context profile, physical traffic, achieved occupancy or a bandwidth ceiling.
Every dispatch is classified; each phase total closes to the frozen reviewer.

|Current native prefill role|Calls|Kernel ms|Share|
|---|---:|---:|---:|
|routed experts and preparation|288|384.261071|30.994%|
|HC projection and mixing|292|321.712462|25.949%|
|Q8-stored SSM input projection/convolution|36|153.989465|12.421%|
|GDN PLE recurrent state|257|122.127051|9.851%|
|other dense F16-compute projections|170|104.649172|8.441%|
|Q8-stored attention projections|12|47.155070|3.803%|
|attention and indexer|36|43.697482|3.525%|
|Q8 dense projection|72|42.581353|3.435%|
|Q8 activation quantization|25|5.582004|0.450%|
|normalization|6|4.631873|0.374%|
|Q8 vocabulary projection|1|3.089475|0.249%|
|expert router|48|2.973876|0.240%|
|activation and casts|4|1.400283|0.113%|
|expert combine and counts|49|0.800457|0.065%|
|embedding|1|0.584784|0.047%|
|runtime buffer operations|242|0.558789|0.045%|

The retained namespace-only grouping puts the HC normalized mixer in the
dense F16 family. This role-aware table moves it to HC, without changing or
discarding any duration. `DenseF16GEMMKernel` is an arithmetic family: the
reached SSM/attention variants have `kHalfWeights=false` and decode Q8_0
weights into F16 operands. They are not uncompressed-weight evidence.
Source flags are checked against the actual selected template signatures;
unknown names fail this replay. Original type counts are not time shares.

[All roles in both phases and arms](HC-REGISTER-EVEN-NORMAL-PREFILL-STAGES.csv);
[every kernel name, call count and duration](HC-REGISTER-EVEN-NORMAL-PREFILL-KERNELS.csv).
Use this retained stage ranking for the next existing P01/P02/P05 item.
No family-level completion, new variant admission or model quality follows.

Plan `3f24ce06d2bdec54111f6827c9034d3e301ccc0bd7b5976258ca5b51a2ad2284`.
Strong `a891bde63c326b860e417d2c641f5297fcc0cf872a896634d7f5635c374c8823`.
Release `2566179506cd2f288ed9ed752a7d7355c94f2e8bdbb26c7f1cb7afc945586bcc`.
