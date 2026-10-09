<!-- SPDX-License-Identifier: MIT -->
# GLM decode long-dispatch audit

This is an offline analysis of the saved `.155` original-GGUF 16K/TG128
same-binary trace. The recorded decode remains **17.684515 s for 128 tokens**;
no outlier is deleted from that result. Of 324,095 decode GPU dispatches,
exactly three exceed 10 ms:

| Saved GPU dispatch | Step / layer (zero based) | One call | Same kernel median | Family without that call, diagnostic only |
| --- | ---: | ---: | ---: | ---: |
| DSA `latent_attention` | 2 / 15 | 1.744235 s | 0.721 ms | 1.019593 s |
| `route_top8` | 83 / 25 | 1.499265 s | 0.120 ms | 0.652390 s |
| Q8 DSA output vector | 6 / 3 | 1.402567 s | 0.362 ms | DSA-output role 0.511029 s |

These three calls total **4.646067 s, or 28.42%** of the measured 16.348283 s
decode GPU kernel sum. The 128 completed steps have a 92.412 ms median and a
95.564 ms p95 of summed kernel durations; the affected steps take 1.837,
1.592 and 1.498 s respectively. The saved 17.684515 s executor result and
its output tokens remain unchanged. The trace places these intervals inside
three distinct GPU kernels at three different steps. It does not distinguish
page migration, device contention, arithmetic corner cases or another cause.
There is no matched `.157` stage trace to transfer the conclusion there.

The ordinary DSA decode path still merits attention, but its cost is closer
to 1.020 s over the other 1,407 calls in this one trace than its raw 2.764 s
family sum suggests. LIE launches one 256-thread CTA per each of 64 query
heads. Each CTA traverses up to 2,051 selected latent rows in the original
F32 dot, softmax and ascending output accumulation. The pinned Kyojin source
splits the selected-key axis into 8 or 16 programs for short-query decode and
combines partials; its F16 dot and online softmax change the numerical order,
so copying that kernel would need independent original-model quality gates.

There is a narrower LIE-owned experiment already available in source. The
prefill `latent_attention_pairs` kernel processes two heads in one CTA and
shares each selected F16 latent load, while retaining the same source-level
per-head F32 accumulation order. Its one-token geometry would be
`position=visible-1`, `tokens=1`, grid `(32,1)`. This halves CTA count and
doubles per-CTA head state, so it could lose occupancy or parallelism despite
reusing loads. No decode dispatch, full-F32 output comparison or performance
measurement exists for that candidate. It should remain an opt-in experiment
against the unchanged 64-CTA decode control when a GPU window is admitted.

[Exact trace hashes, dispatches and arithmetic](../config/glm53-decode-stall-attribution.json),
[offline validation](../evidence/glm53-decode-stall-attribution-r1.json),
[Q8 role breakdown](GLM53-DECODE-Q8-ROLES.md),
[same-binary r1/r2 stall comparison](GLM53-PAIRED-STALLS.md).
