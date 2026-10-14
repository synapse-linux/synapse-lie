<!-- SPDX-License-Identifier: MIT -->
# Kyojin sparse PV output-split trial

Pinned Kyojin has an optional `EXL3_DSA_LAT_OSPLIT` that assigns disjoint
latent output columns to separate programs. The first-party LIE trial assigns
two 256-column halves of each 512-column GLM head to two HIP CTAs. It keeps
the existing query, selected keys, F16 probability rounding, per-element key
accumulation order, original antirez GGUF and C17 scratch/state unchanged.
Only sparse PREFILL launches the altered PV kernel; DECODE is untouched.
No Kyojin runtime, EXL3 pack or numerical source is imported.

The code object shows a real resource reduction: **136 to 88 VGPR/thread**
and **26,112 to 13,824 bytes LDS/CTA**, with no spills in either body. The
split repeats scores/probability reads across the two CTAs. Four synthetic
GPU cases pass, including a split-continuation case and a 2048-token chunk;
150,136,532 checks run and 0/600 sampled FP64 comparisons exceed the existing
limit. This is operator evidence, not full-model quality qualification.

The original-weight diagnostic uses the same 16,384 physical token IDs,
eight 2048-token chunks, context capacity 32,768, cache off, greedy AR and
TG128 as the two saved immediate-parent runs. The identical installed ROCm
profiler records each run. Both the new and parent model outputs have the
same 128 generated IDs. All times below are measured, with no outlier
removal; Kyojin's published EXL3/MTP figures are not a matched control.

| Measure | Parent r1 | Parent r2 | PV split2 r1 |
|---|---:|---:|---:|
| Prefill seconds | 66.723714 | 67.175051 | 74.077436 |
| Prefill tokens/s | 245.550 | 243.900 | 221.174 |
| Sparse PV kernel sum, seconds | 8.094155 | 8.094132 | 8.226845 |
| Sparse QK kernel sum, seconds | 8.173195 | 8.322370 | 8.983293 |
| Q4 MMQ kernel sum, seconds | see parent trace | 3.957957 | 6.340648 |
| Decode seconds | 12.577806 | 14.816202 | 17.998640 |
| Complete job seconds | 84.569306 | 87.558725 | 286.371224 |

PV itself is **0.133 seconds slower** against parent r2. The full prefill
regression is larger but QK, Q4 and other unchanged stages also slow down.
The new job includes about 190 seconds outside the measured prefill/decode,
consistent with a cold model-page/setup effect; no cause is established from
that single run. DECODE is unchanged and its variable timing is not charged
to the PV code. Reduced register/LDS use alone did not improve this kernel.
The trial is **not promoted** and a repetition has low expected value without
first changing its duplicated work or memory access pattern.

The active source is restored, and the rebuilt benchmark SHA256 is exactly
`498ef547da6f70acb40a4c5742c65da8984243448272081685ba89897df916a6`,
the saved positive scaled-query parent. The trial patch, frozen source archive,
candidate binary, compressed raw trace, actual exits, analysis and failed
initial restore attempt are retained. Both .155 windows exit0, preserve the
original model six-stat identity, retire all owned processes/groups and pass
independent strong closure with KFD empty and the original lease free.
Four start/final peer notices per window were attempted, but the MCP loopback
transport failed; delivery is not claimed. No .157, foreign process, service,
dependency, tuning or model conversion action occurred.

The next high-value Kyojin transfers use original-format operations: reduce
the **8–9 second QK** or **5.1 second DSA index-score** cost without enlarging
per-CTA register pressure, or fuse compatible KDA preparation/gate stages.
EXL3 expert kernels and MTP rates require different model formats/state and
cannot be copied into the antirez Q2 path. These are bounded hypotheses, not
promised speedups.

- [Exact plans, exits, resources and hashes](../config/glm53-sparse-pv-split2-trial.json)
- [Reapplicable first-party patch](../experiments/glm53-sparse-pv-split2.patch)
- [Model stage attribution](../config/glm53-sparse-pv-split2-model16k-attribution.json)
- [Pinned Kyojin source](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/attention_fn/dsa_triton.py#L1583)
