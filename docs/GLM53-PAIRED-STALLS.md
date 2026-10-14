<!-- SPDX-License-Identifier: MIT -->
# GLM same-binary stall comparison

The saved `.155` original-GGUF 16K/TG128 r1 and r2 runs used the same
candidate executable SHA256 `c9a4b6d70416401e335086029f3e97dc8bc8bc5787fb2c908f2be47ca289f12e`,
physical-token input and 8 × 2,048 prefill/TG128/cache-off contract. The
offline comparison finds the **same dispatch IDs and complete GPU launch
metadata** for all 28,775 prefill and 324,095 decode calls. Thus the large
rate difference between these two runs is not evidence of a changed GPU
algorithm or launch shape. The 128 recorded output IDs match the saved
control in both runs; this is not an independent quality check.

| Saved phase | r1 | r2 | r1 − r2 |
| --- | ---: | ---: | ---: |
| Executor prefill | 92.288 s, 177.532 tok/s | 63.044 s, 259.881 tok/s | 29.244 s |
| Prefill GPU kernel sum | 77.222 s | 62.902 s | 14.320 s |
| Prefill calls over 500 ms | 5, totaling 17.400 s | 3, totaling 3.642 s | 13.758 s |
| Prefill GPU idle gap | 15.063 s | 0.140 s | 14.922 s |
| Executor decode | 27.467 s, 4.660 tok/s | 17.685 s, 7.238 tok/s | 9.782 s |
| Decode GPU kernel sum | 20.706 s | 16.348 s | 4.358 s |
| Decode calls over 10 ms | 7, totaling 8.933 s | 3, totaling 4.646 s | 4.287 s |
| Decode GPU idle gap | 6.762 s | 1.337 s | 5.425 s |

The decode calls over 10 ms account for **98.39%** of the difference in
kernel sums; the sums of the calls below that threshold differ by only
0.070 s. The difference in idle gaps is dominated by one **5.406663 s**
r1 interval between dispatch 239527 (`hc_decode_bf16`) and 239528
(`hc_split`). The same dispatch boundary in r2 is **4,328 ns**. The r1
`hc_split` HIP launch call finished about 15.10 ms *before* its preceding
kernel ended, and a 5.627 s `hipStreamSynchronize` call overlaps the GPU
idle interval. The saved memory-copy and allocation traces record no
overlapping operation in that interval. The trace therefore shows queued
work waiting while the GPU stream was idle; it cannot identify the driver,
device, memory-residency or external cause.

The prefill pair reinforces the measurement problem: 96.07% of its kernel-sum
difference lies in calls over 500 ms, and its idle-gap difference is 14.922 s.
The largest r1 prefill gap is 14.913 s, coincident with the already documented
long HIP logits-transfer call; its recorded device copy was short. These
thresholds isolate intervals for diagnosis, **not** a corrected PP/TG rate.
Both original executor times and all long calls remain in the table. None of
these `.155` rates replaces the matched `.157` GLM control.

## Consistent numerical work in the two saved traces

The same offline tool reuses the original profiler's kernel-family classifier
and checks every family count and sum against both saved attributions. The
table shows **only diagnostic sums of calls below the stated thresholds**;
it is not a new run, a normalized benchmark or an estimate of achievable
throughput. All excluded calls remain in the original table above.

| Prefill family, calls below 500 ms | r1 | r2 |
| --- | ---: | ---: |
| Paired IQ2 expert gate/up | 10.688 s | 10.525 s |
| Sparse DSA value pass (PV) | 8.275 s | 8.056 s |
| Scaled Q2 expert down | 6.762 s | 6.723 s |
| Chunk KDA | 6.519 s | 6.533 s |
| Dense Q8 I8 | 5.868 s | 5.826 s |

| Decode family, calls below 10 ms | r1 | r2 |
| --- | ---: | ---: |
| Q8 vectors | 4.260 s | 4.252 s |
| IQ2 expert vectors | 1.554 s | 1.535 s |
| DSA attention | 1.033 s | 1.020 s |
| Q4_K vectors | 0.901 s | 0.897 s |
| Expert routing | 0.701 s | 0.689 s |

After isolating the long intervals, Q8 vectors are the largest repeatable
decode kernel family in this pair: 4.252 s, or 36.34% of r2's 11.702 s
below-threshold kernel sum. The source-level decode priority is therefore
the active Q8 vector path before a DSA attention rewrite. In prefill, paired
IQ2 is the largest consistent family at 10.525 s; PV, Q2 down, KDA and dense
Q8 follow. These are **priority indicators for source experiments**, not
promised savings. Their exact output, whole-model PP/TG and quality still
need the normal gates after any change.

For the next admitted original-model GPU window, compare repeated paired
rates and per-dispatch traces. Collect residency/fault and device scheduling
counters if available before attributing isolated seconds to a numerical
kernel. Separate that diagnosis from the opt-in two-head DSA decode candidate
and from source changes to expert/Q8 work. No new GPU run is part of this
audit.

Reproduce offline from the saved, SHA-verified traces:

```sh
python3 tools/glm53-paired-stalls.py \
  --left-profile config/glm53-index-wmma-bound-model16k-attribution.json \
  --left-trace evidence/glm53-index-wmma-bound-model16k-155-r1/glm53-index-wmma-bound-model16k-r1-trace_kernel_trace.csv \
  --right-profile config/glm53-index-wmma-bound-model16k-r2-attribution.json \
  --right-trace evidence/glm53-index-wmma-bound-model16k-155-r2/glm53-index-wmma-bound-model16k-r2-trace_kernel_trace.csv \
  --output config/glm53-paired-stall-r1-r2.json \
  --family-output config/glm53-paired-family-r1-r2.json
```

[Exact calculation and input hashes](../config/glm53-paired-stall-r1-r2.json),
[exact family attribution](../config/glm53-paired-family-r1-r2.json),
[offline validation receipt](../evidence/glm53-paired-stall-r1-r2-validation.json),
[family validation receipt](../evidence/glm53-paired-family-r1-r2-validation.json),
[saved candidate binary pin](../config/glm53-index-wmma-bound-model16k-r2-trial.json),
[original same-binary qualification](GLM53-INDEX-WMMA-BOUND.md#same-binary-original-model-repeat),
[decode single-trace audit](GLM53-DECODE-STALLS.md).
