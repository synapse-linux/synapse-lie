<!-- SPDX-License-Identifier: MIT -->
# Flash routed prefill: Qwen compact expert path

The subsequent [dense Q8 change](GLM53-DENSE-Q8.md) connects Qwen's F16/I8
matrix dispatch and lowers PP12.468642→12.054312s on the same diagnostic
contract. The historical dense-gap row below is superseded by that evidence;
compact expert numerical limits remain unchanged.

The previous GLM candidate imported Qwen's generic MMQ numerical bodies. That
does **not** implement Qwen Q2's main optimized expert prefill path. In the
retained LIE-Q2 executor, IQ2 gate/up plus Q2 down at hidden2560/FF640 select
compact padded expert buckets, paired IQ2 F16 WMMA with fused SwiGLU, scaled
activation rows and the specialized Q2 down kernel. They bypass generic MMQ.
GLM's hidden4096/FF2048 graph called separate IQ2 MMQs, materialized both
outputs, applied its clamp10 SwiGLU and called generic Q2 MMQ. Reusing formats
and low-level arithmetic alone was an incomplete application of the requested
LIE/Qwen-first priority. The default-OFF candidate now connects that compound
path to the actual C17 prefill graph. Decode still uses separate gate/up vectors.

The retained source is the qualified owned LIE-Q2 snapshot under
`worktrees/antirez-compat-audit/.deps/gufo-q2-curve-q2`, not foreign DS4 code.
Relevant functions are `Executor::MoeExperts`, `RoutedF16GEMMKernel`,
`RoutedGatedIQ2Gemm`, `PackQ2ScaledRows` and `RoutedQ2ScaledGemm`.
The original Q2 launchers require logical640/physical768; GLM requires2048/2048.
The paired Qwen epilogue also lacks GLM's gate/up clamp. The port adapts both
differences; original-model quality still needs qualification. F16 activation packing
must be reported as a numerical change, not merely a scheduling optimization.
The C17 graph, stream/resource ownership, routing weights, ordered expert sum
and persistent GLM state remain LIE's responsibility.

## Connected compact path —2026-10-08

The C17 plan bounds padded expert rows and both tile lists for arbitrary
skew/repeated IDs. Existing GPU maps feed a bounded device scan and compact
row lists; no expert-count transfer or host wait is added. IQ2 gate/up uses
paired F16 WMMA with GLM's asymmetric gate clamp10, symmetric up clamp10 and
original SwiGLU expression. Power-of-two row scaling feeds the selected Q2
down kernel at the actual FF2048 width. Stored weights are not converted.

The shared expert consumes `GB_FF_UP` before that allocation becomes the
compact scratch arena. All44 batch buffers remain owned by the same session;
the2048-token allocation count and persistent KDA/DSA state are unchanged.
One-token prefill tails remain PREFILL. Private wrappers validate owners,
extents, alignment, writable aliases and live route tickets before mutation.
The existing scope drains work on failure before publishing any result.

Release and native ASan/UBSan/LSan pass the two focused layout checks and the
three graph/lifetime/contract checks. The host graph captures every original
weight role,42 paired expert compositions per block, both projection failure
points and the original map/cancellation/publication boundaries. These are
host checks, separate from the following actual GPU comparisons.

Six distinct GPU geometries are exercised, from one token through original
T2048/H4096/FF2048/E288/top8. T8/33/65/1024/2048 fused middle arrays match
separate original GPU IQ2 projections followed by GLM batch SwiGLU byte for
byte; the original-shape middle comparison covers134217728 bytes. Small
independent dots are exhaustive; large dots are sampled. Maps, inputs,
weights, guards, finite outputs and invalid-buffer refusals are also checked.

**The independent numerical cohort does not fully pass.** The unchanged
`8e-5 + 5e-5*abs(expected)` threshold has48 exceedances at T8 and430 at T65
on high-amplitude synthetic inputs. R3 maximum absolute error is0.003074646.
R1 stops at the first T8 exceedance. R2 adds the GPU fusion control, then
finds a fixture-only error: scalar SwiGLU refuses the T33 batch extent. R3
uses the existing batch entry and runs only the remaining cases. All three
actual child/runner exits are1 and remain preserved. The full-shape sampled
dots pass, but that neither erases the other failures nor proves model quality.

One new original-weight run uses the same unchanged synapse-lie-bench and
physical2048/chunk2048/capacity4096/C1/greedy/TG128/cacheOFF/warm0/reps1 contract.
Neither retained control is rebuilt or rerun. The profiler independently
confirms42 paired IQ2 and42 scaled Q2 launches, no expert generic MMQ in
prefill,788 logical prefill projections in746 projection kernels, and the
unchanged810 logical projections per decode step.

| Instrumented diagnostic, seconds | Earlier decode-fixed | Immediate cap4 parent | Compact expert candidate |
|---|---:|---:|---:|
| Executor prefill |16.669541|19.605964|12.468642|
| Executor decode,128 tokens |13.687074|15.125167|14.770148|
| IQ2 expert kernel sum |2.722262|1.924882|1.361396|
| Q2 expert kernel sum |3.179052|2.592325|0.841786|
| DSA attention kernel sum |4.020190|4.979359|4.020135|
| KDA kernel sum |1.359614|2.510284|1.084119|
| Prefill gap outside GPU busy union |0.031205|2.212641|0.018796|
| Decode kernel sum |12.328746|12.283354|12.407256|
| Setup hipHostRegister API |3.037091|59.183184|3.473204|
| Complete core job |36.493554|102.209527|33.390346|

The expert kernel sum falls4.517207→2.203182 seconds against the immediate
parent. Complete prefill is36.404% shorter against that parent and25.201%
shorter against the earlier control. All unrelated gaps/outliers remain in
the table. These are single instrumented .155 observations, not matched .157
performance qualification or a normalization of either retained result.

Both runs emit128 tokens and finish by length, but the candidate differs at
token0 (785 versus23591). The complete decoded continuations are retained;
they address the project-notes prompt differently. No logits comparison or
independent task-quality score exists for this slice. Unchanged stored formats,
synthetic fusion equivalence and readable text do not establish no degradation.
The candidate therefore remains opt-in and independently unqualified for quality.

Remaining priorities are independent quality/state checks, DSA prefill
attention (4.020135s), and decode Q8/BF16 projections. The actual Qwen fused
IQ2 decode gate/up entry is still missing; the current two separate calls
cost1.513196s combined in this trace. Reactive FIFO submission avoids an extra
host count wait here; this experiment does not isolate a reactive speedup.

The model exits0 with CPU peak92.125°C;478 frozen files and original six-stat
identity verify. Release16:42:17.202208UTC and independent closure
16:42:28.170579UTC verify retired owned processes/groups, KFDempty, collection
hashes and original52/110474256 lease free. All four final notices succeed.
No other host is used. Exact raw traces are retained and a hash-verified
lossless archive supplies the checkpoint without committing the large CSVs.

[Operator results and preserved failures](../config/glm53-qwen-routed-functional-qualification.json),
[original-model result](../config/glm53-qwen-routed-model-qualification.json),
[complete attribution](../config/glm53-qwen-routed-attribution-155-r1.json).

## Remaining distance from Qwen

The current instrumented2048→128 GLM observation is equivalent to164.252 PP
and8.666 TG tokens/s. It is still far from the retained Qwen model rates; no
matched cross-model performance result or profiler-overhead estimate exists.
The12.468642-second prefill contains12.448377 seconds of GPU kernels and only
0.018796 seconds outside their busy union. Host gaps therefore do not explain
this prefill result; profiling overhead itself remains unmeasured.

Original metadata gives Qwen48 routed layers, hidden2560, FF640 and top10;
GLM has42 routed layers, hidden4096, FF2048 and top8. Counting logical
gate/up/down multiply-accumulates gives3.584 times as much routed-expert work
per GLM token. Qwen's padded down width768 changes the physical arithmetic
ratio to3.36. These exclude dense/shared experts, attention and other roles,
and are not whole-model throughput forecasts.

The fast-path reuse is still incomplete outside routed prefill:

| Remaining area | Current GLM kernel time, seconds | Concrete implementation gap |
|---|---:|---|
| DSA prefill attention |4.020135|Two heads share each key, but each lane still serially accumulates512 dimensions with strided key access; no multi-query attention tiling |
| Dense Q8 prefill plus K128 |2.095083|Generic MMQ/direct groups; Qwen dispatches DenseF16Gemm or tiled W8A8Gemm by shape |
| BF16 and F32 router prefill |1.725249|Four-token F32 groups; Qwen uses matrix GEMM for wide batches |
| Q8 decode |4.238408|Generic MoE vector entry used for dense projections; Qwen has dedicated dense GEMV and gate/up fusion |
| BF16/F32 decode |2.258417|Original scalar format decoding/matrix-vector path, lacking role-specific loads and reuse |
| IQ2 decode gate/up |1.513196|Two projections and separate SwiGLU; fused Qwen entry remains missing |

The Q8 single-token dedicated and generic entries have very similar inner dot
arithmetic. Merely changing their names/entry points promises no large gain;
fusion, input reuse and matrix tiling need actual measurements. The DSA and
dense-prefill gaps are architectural work in the implementation, not evidence
that GLM inherently needs all the observed extra time. Next changes must retain
the same benchmark contract and original Flash semantics, with explicit
numerical/quality qualification for any changed accumulation or narrowing.

[Metadata, arithmetic counts, dispatch sources and exact profile values](../config/glm53-qwen-cost-audit.json).

## Original stored formats

The Qwen Q2 AR reference has96 IQ2_XXS gate/up tensors and48 Q2_K down tensors.
Its two stored Q4_K gate/up tensors belong to the unused MTP predictor. The
GLM model actually uses Q4_K for Q/K in its34 KDA layers, hence68 prefill
invocations. Historical profiler categories named `Qwen Q4 MMQ/vectors`
describe the imported numerical module, not Qwen AR's tensor quantization.
No GLM or Qwen weights are converted. See the
[Qwen format contract](Q2-FORMAT-CONTRACT.md) and GLM's role definitions.

## Earlier bounded generic-MMQ grid experiment

Only the prepared routed MMQ launch grid changes from256 to4 column blocks
per expert at2048 tokens. The unchanged kernel's column stride still consumes
every logical tile; dense launches and standalone full-grid controls retain
their old geometry. No unique-ID or balanced-bucket assumption is made.
This remains inside the default-OFF optimized candidate, not a released speedup.

Six GPU cases pass full output-byte comparisons against the original full-grid
launch, including skewed/repeated/invalid IDs, all-invalid maps, tile widths
16/32/64/80 and actual IQ2/Q2 dimensions at257/2048 tokens. Sampled conditioned
FP64 dots have maximum absolute error4.965605e-7. Focused native layout tests
pass in Release and ASan/UBSan/LSan. Their large elementary assertion count is
not a model-quality sample count.

One new original-model trace uses the unchanged synapse-lie-bench, physical2048
IDs, chunk2048, capacity4096, C1/greedy, TG128, cacheOFF, warmups0/repetitions1
on the owner-reserved .155. The retained control is the preceding decode-selector
trace; it is not rebuilt or rerun. All128 output IDs remain identical.

| Diagnostic duration, seconds | Retained full grid | New bounded grid |
|---|---:|---:|
| Complete executor prefill |16.669541|19.605964|
| Complete executor decode |13.687074|15.125167|
| IQ2 expert kernel sum |2.722262|1.924882|
| Q2 expert kernel sum |3.179052|2.592325|
| DSA attention kernel sum |4.020190|4.979359|
| KDA kernel sum |1.359614|2.510284|
| Prefill gap outside GPU busy union |0.031205|2.212641|
| Decode kernel sum |12.328746|12.283354|
| Setup hipHostRegister API |3.037091|59.183184|
| Complete core job |36.493554|102.209527|

The complete request is slower; no end-to-end gain is established. IQ2 and
Q2 kernel medians also fall29.004→22.527ms and76.688→62.022ms respectively,
but this instrumented single pair cannot establish canonical throughput.
Unchanged DSA/KDA kernels have large outliers, and both phases have larger GPU
gaps. The trace attributes setup time to host registration; it does not prove
why registration or those gaps became slower. No outlier is removed, no new
median benchmark replaces the original contract and no rate is promoted.

The small launch-policy change is preserved as a functionally qualified
fallback candidate. Further grid tuning is deferred in favor of the missing
main Qwen path. Independent full-model quality, persistent GPU state,
fault/cancellation, long-context fit and matched .157 performance remain open.

Both GPU windows and analysis exit0; maximum model CPU temperature94.5°C.
Model six-stat identity and460 frozen source hashes verify. Final model
release15:41:59.871803UTC and independent strong closure15:42:21.637638UTC
verify all owned processes/groups retired, global KFDempty, collection hashes
and the original52/110474256 lease free. All four final notifications succeed.
No .157 workload, remote cleanup, dependency installation or tuning occurs.

[Component receipt](../config/glm53-mmq-grid-functional-qualification.json),
[model receipt](../config/glm53-mmq-grid-model-qualification.json),
[complete trace attribution](../config/glm53-mmq-grid-attribution-155-r1.json).
