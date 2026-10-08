<!-- SPDX-License-Identifier: MIT -->
# Original BF16 matrix prefill

On 2026-10-08, the new candidate completes the same original-model 16K
diagnostic at **221.015 prefill tokens/s**, versus the saved immediate Kyojin
KDA parent at **197.706** (+11.789%). The 1,050 BF16 projections fall from
13.031105 to 1.673897 seconds. This is one instrumented .155 observation;
quality, .157 performance and the long-context curve remain unqualified.

## Implementation and references

Kyojin's [wide hgemm path](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/hgemm.cu)
motivates replacing four-token scalar dot groups with a matrix kernel.
Its F16 weight/input and library-tuning contract is not interchangeable with
LIE's original BF16 weights and F32 activations. No library tuning, dependency
installation, whole-weight conversion or external executor is introduced.

The first-party `bf16_matrix.hip.cpp` uses the owned Qwen experience with LDS
tiling, swizzled fragments and overlapping the next stage's loads with WMMA.
Weights are read directly from their immutable original BF16 mapping. Each
activation is decomposed into three BF16 terms inside the block, retaining
the ordinary normalized F32 mantissa. Separate F32 products are accumulated
over 128-column partials, then merged with compensated F32 additions. Very
small residuals can underflow; equivalence over the entire F32 domain is not
claimed. The summation order differs from the original wave reduction.

There is one launch per projection, no new GPU allocation or persistent
buffer, and no model/state format change. Tiles are 32x32 for M<=32 and 64x64
otherwise. The model trace reports 200/176 VGPRs, respectively, and zero
private scratch for both. C17 selects the option only inside PREFILL for
32..2048 tokens. DECODE and smaller prefill tails retain their prior paths.
`LIE_GLM53_BF16_MATRIX` defaults OFF and requires explicit batch prefill.

## Numerical progression

Both runs use the existing `test_glm53_numeric_gpu --bf16-matrix-only`, with
synthetic original-format read-only mapped weights and F32 GPU inputs. All
output elements are compared with the original GPU projection; 5,248 dots
also use independently decoded weights and FP64 sums. The unchanged
tolerance is `8e-5 + 5e-5*abs(reference)`. Guard regions, short extents,
unaligned inputs, invalid dimensions and output/input overlap are checked.
Actual-shape input/output working sets exceed MALL; the timings remain
single paired operator diagnostics, not model rates.

The first version keeps an uninterrupted WMMA accumulation. At K16384 it
has 6,291 full-array violations and 146 sampled FP64 violations. Its exit1
and timings are preserved. The second changes only the accumulation to
128-column partials with compensated merging. All six cases pass with zero
violations; the worst sampled mHC FP64 error is 0.000004901. No tolerance is
relaxed, failed evidence discarded or reference model rebuilt.

| Actual geometry K/M/T | Original operator ms | New operator ms |
|---|---:|---:|
| mHC 16384/24/2048 | 10.874351 | 1.276048 |
| Index 4096/128/2048 | 8.732697 | 0.369214 |
| Index QB 1536/4096/2048 | 53.594990 | 3.659476 |
| Index weights 4096/32/2048 | 3.434332 | 0.224272 |

## Matched original-model result

Original antirez GLM5.3-Flash, 16,384 identical physical IDs, eight complete
2048-token chunks, TG128, C1 greedy AR, capacity32768, cache0, warmups0,
repetitions1 and the same installed profiler. Only the new candidate runs.
Input ID SHA256 is
`5fea86e26f8ab3090a397a44fb84a689e08ceb10aee851ad6b0aaa714c7830e5`.

| Metric | Saved mHC parent 46daff58 | Saved Kyojin parent 1cbbf447 | BF16 candidate 8521151a |
|---|---:|---:|---:|
| Prefill seconds | 86.899925 | 82.870397 | 74.130763 |
| Prefill tokens/s | 188.539 | 197.706 | 221.015 |
| Decode seconds | 13.214979 | 13.313600 | 16.809666 |
| Decode tokens/s | 9.686 | 9.614 | 7.615 |
| First token seconds | 91.443066 | 105.027765 | 80.744780 |
| Complete job seconds | 106.146096 | 119.887952 | 98.899001 |

The BF16 kernels save 11.357207 seconds (-87.155%); net prefill saves
8.739634 seconds. Other stages vary: KDA rises from6.384705 to7.628071s.
The complete job also includes model registration, which falls from
18.545562 to5.736167s although its implementation is unchanged. No duration
is subtracted and no cause is assigned without evidence.

Decode is slower. Its unchanged Q8 vector route contains a 2.858804-second
dispatch and another of0.123172s. Neither is removed from the reported rate;
the source of these long calls remains open. The new matrix kernel has zero
decode invocations. Outputs match the immediate parent's first12 IDs and
then differ, while both produce128 tokens and finish by length. An operator
tolerance pass does not establish semantic equivalence or model quality;
the included parent Kyojin KDA remains an experimental arithmetic change.

The analyzer confirms 1,050 matrix calls, zero old BF16 grouped calls in
prefill, all2,720 Kyojin KDA stages, 6,458 logical prefill projections and
810 projections per generated token. Release and native ASan/UBSan/LSan
host suites pass4/4 each; default-OFF graph1/1 and analyzer12/12 pass.
These are host checks, not device sanitizer coverage.

## Evidence and next work

- [Qualification and full comparison](../config/glm53-bf16-matrix-qualification.json)
- [Runtime attribution](../config/glm53-bf16-matrix-model16k-attribution.json)
- [Frozen model plan](../config/glm53-bf16-matrix-model16k-155-r1-plan.json)
- [Complete benchmark output](../evidence/glm53-bf16-matrix-model16k-155-r1/bench.jsonl)
- [Verified compressed raw trace](../evidence/glm53-bf16-matrix-model16k-155-r1/raw-trace-archive.json)

The tested binary SHA256 is
`8521151a6f25e8a1f6edbc84e7d257441ff634a06555b6a9a9d739e0ace97e19`,
retained under `run/glm53-bf16-matrix-r2/candidate/`. All three windows are
collected and strongly closed. Model exit0, CPU peak94.875C, original USB
six-field identity unchanged; no .157 action, cleanup or reservation.
Peer notifications were attempted at start/closure but the MCP transport
was unavailable. The owner's .155 reservation requires notification only.

Next useful targets in this exact trace are sparse QK/PV (17.015s), routed
experts (17.107s), KDA preparation/triangular solve/output (within7.628s),
the original F32 router (6.528s) and index scores (5.067s). Review Kyojin's
blocked KDA preparation and gate/output fusion before adding more generic
kernels. For decode, inspect the long Q8 calls and adapt Kyojin's low-rank
gate/output fusion to original Q8 weights. A benefit in one phase must be
selected in that phase; no reactive scheduling gain is inferred from these
arithmetic changes. Full model quality and native state continuation remain
required before promotion.
