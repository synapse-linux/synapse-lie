<!-- SPDX-License-Identifier: MIT -->
# GLM decode Q8 cost by projection role

This is an offline reanalysis of the saved `.155` original-GGUF 16K/TG128
same-binary trace. It adds no GPU run and does not replace the canonical
`.157` decode rate. The decode phase records 56,320 Q8 vector launches over
128 tokens, totalling 5.654797 s of the 16.348283 s GPU kernel sum. The C17
graph issues 45 attention outputs followed by 45 FFN outputs per token. Its
layer order (`layer % 4 == 3` uses DSA, and layers 0–2 use dense FFN) and the
original role shapes let the saved launch grid identify the Q8 roles.

Each token has exactly 90 Q8 launches with 4,096 outputs, 102 with 8,192
outputs, 84 shared-expert gate/up launches with 2,048 outputs, and one
154,880-output vocabulary launch. All 128 steps match that inventory; the
role sums reproduce the original Q8 stage duration exactly. The source
revision and 84 MiB trace are hash-pinned in the analysis output, and the
reader refuses a changed C17 role/launch source or an incomplete step.

| Q8 role | Calls | Saved GPU seconds | Median per call |
| --- | ---: | ---: | ---: |
| DSA attention output, K16,384→M4,096 | 1,408 | 1.914 | 0.362 ms |
| KDA attention output, K8,192→M4,096 | 4,352 | 0.812 | 0.186 ms |
| KDA value, K4,096→M8,192 | 4,352 | 0.721 | 0.165 ms |
| Shared FFN gate and up, K4,096→M2,048 | 10,752 | 0.535 | about 0.049 ms |
| Vocabulary head, K4,096→M154,880 | 128 | 0.379 | 2.959 ms |
| Shared FFN down, K2,048→M4,096 | 5,376 | 0.270 | 0.050 ms |

One DSA output launch, dispatch 44333 at decode step 6/layer 3, lasted
**1.402567 s**. It is 24.80% of all recorded Q8 vector time and 3,871 times
that role's median. The immediately preceding Q8 activation pack took
0.001964 ms, and the next `hc_expand` starts immediately after the long
kernel. The profiler attributes the interval to this GPU dispatch; it does
not identify the cause. Retaining the outlier, DSA output is the largest Q8
role. Subtracting only that one call as a *diagnostic* leaves 0.511029 s of
DSA output work across the other 1,407 calls. No published PP/TG value is
recomputed without it.

This changes the next experiment choice. The raw 1.914 s DSA-output sum
cannot be treated as a repeatable per-call optimization opportunity. Check
that dispatch's residency/fault counters if a future admitted trace can
collect them. For steady Q8 kernel work, KDA output (0.812 s), KDA value
(0.721 s), and shared gate/up (0.535 s) are larger grounded surfaces. The
separate DSA-attention and expert-routing families cost 2.764 s and 2.188 s
in this same decode trace, so a narrow Q8 change alone cannot explain the
whole plain-decode gap. Kyojin's reported decode also uses MTP, which is not
the same one-token workload.

Reproduce the role table with
`python3 tools/glm53-decode-q8-trace.py --trace evidence/glm53-index-wmma-bound-model16k-155-r2/glm53-index-wmma-bound-model16k-r2-trace_kernel_trace.csv --attribution config/glm53-index-wmma-bound-model16k-r2-attribution.json --output config/glm53-decode-q8-role-attribution.json`.
The [machine-readable result](../config/glm53-decode-q8-role-attribution.json)
contains every role; [validation and command exits](../evidence/glm53-decode-q8-role-attribution-r1.json)
record the offline check.
