<!-- SPDX-License-Identifier: MIT -->
# Current normal Qwen stage costs — R363

CPU-only attribution of already-qualified R362traces: selected R361normal
candidate versus retained R334normal control, original Qwen Q2. PP2048/
TG1/C1/chunk2048/capacity262273/YaRN2/cache0/noMTP; actual native inputs/
outputs/images and frozen timing identities are verified. These traces
are not the separate unprofiled TG128throughput or a long-context profile.
Every observed PP/decode dispatch is classified; kernel sums, interval
unions/overlap/gaps/span close to the unchanged frozen reviewer. Initial
GPUwork before the prefill boundary stays explicitly separate.

## Current selected prefill

|Role|Calls|Kernel ms|Share|Mean us|p95 us|
|---|---:|---:|---:|---:|---:|
|routed experts and preparation|288|382.129806|31.227%|1326.840|3287.151|
|HC projection and mixing|292|308.658007|25.223%|1057.048|1667.355|
|Q8-stored SSM input projection/convolution|36|153.279640|12.526%|4257.768|4370.402|
|GDN PLE recurrent state|257|122.621469|10.020%|477.126|2309.018|
|Q8-stored generic dense projections|86|85.018035|6.947%|988.582|2037.706|
|Q8-stored attention projections|12|46.878220|3.831%|3906.518|3972.693|
|attention and indexer|36|43.855578|3.584%|1218.210|3762.619|
|Q8 dense projection|72|42.531819|3.476%|590.720|1826.751|
|F16-stored dense projections|84|19.329483|1.580%|230.113|367.830|
|Q8 activation quantization|25|5.645126|0.461%|225.805|286.672|
|normalization|6|4.553597|0.372%|758.933|1099.130|
|Q8 vocabulary projection|1|3.072957|0.251%|3072.957|3072.957|
|expert router|48|3.003956|0.245%|62.582|68.718|
|activation and casts|4|1.351604|0.110%|337.901|634.383|
|expert combine and counts|49|0.801259|0.065%|16.352|3.480|
|embedding|1|0.576865|0.047%|576.865|576.865|
|runtime buffer operations|242|0.424150|0.035%|1.753|2.560|

Kernel sum/union 1223.731571/1223.731571ms; span1231.586187ms, gap7.854616ms, busy99.362%. No overlap in this trace.

## Current selected decode

|Role|Calls|Kernel ms|Share|Mean us|p95 us|
|---|---:|---:|---:|---:|---:|
|Q8 dense projection|218|14.210538|41.329%|65.186|192.395|
|HC projection and mixing|290|7.087612|20.613%|24.440|33.759|
|routed experts and preparation|96|4.854631|14.119%|50.569|55.358|
|Q8 vocabulary projection|1|2.855403|8.304%|2855.403|2855.403|
|small dense projection|84|1.887865|5.490%|22.475|29.679|
|GDN PLE recurrent state|149|1.239365|3.604%|8.318|25.759|
|attention and indexer|96|1.125924|3.275%|11.728|78.158|
|Q8 activation quantization|314|0.438348|1.275%|1.396|1.800|
|expert router|48|0.284233|0.827%|5.922|6.360|
|expert combine and counts|48|0.160354|0.466%|3.341|3.720|
|activation and casts|109|0.112518|0.327%|1.032|1.480|
|normalization|18|0.112357|0.327%|6.242|23.280|
|embedding|1|0.007920|0.023%|7.920|7.920|
|runtime buffer operations|1|0.007240|0.021%|7.240|7.240|

Kernel sum/union 34.384308/34.384308ms; span43.368155ms, gap8.983847ms, busy79.285%. No overlap in this trace.

## Exact scope of the byte arithmetic

The current64-thread cooperative input grid resolves36calls atM16384/
K2560and12atM13312/K2560; each CTA covers one original output row.
Q8_0stores34bytes per32weights. Vocabulary uses the already qualified
lossless planar layout atM248320/K2560with32threads/row. Decode divisor1
is confirmed by three independent48-call layer families.

|Current decode operator|Unique logical weight bytes/step|Kernel ms|Requested weight GB/s|
|---|---:|---:|---:|
|Q8 K-cooperative input|2,038,824,960|8.800645|231.668|
|Planar Q8 vocabulary|675,430,400|2.855403|236.545|

These are requested unique-weight rates, not physical DRAM counters,
sustainable bandwidth or a hardware limit. Repeated scales, transaction
widths, input/cache reuse and the rest of decode are not priced as DRAM.
Do not use this comparison to reject a lossless coalescing/instruction
change. No power/clock sweep, tuning, new GPU run or model mutation.

[All roles, both arms and phases](CURRENT-NORMAL-STAGES.csv);
[every kernel, geometry, mean/p95 and signed source](CURRENT-NORMAL-KERNELS.csv).
Storage follows the selected template/caller: F16compute is not a claim
of F16stored weights. Unknown symbols/ambiguous templates and invalid
trace records fail the analysis. All prior negative variants remain.

Next inspect the dominant reached Q8-input load contract and existing
planar pack before a distinct current two-wave lossless layout trial;
preserve dot/product/FMA/reduction order, charge preparation/residency,
and retain native prefill/MTP fallback. This is intake, not admission.
