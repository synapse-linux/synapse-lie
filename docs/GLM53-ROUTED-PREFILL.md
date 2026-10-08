<!-- SPDX-License-Identifier: MIT -->
# Flash routed prefill: launch experiment and missing Qwen fast path

The current GLM candidate imports Qwen's generic MMQ numerical bodies. That
does **not** implement Qwen Q2's main optimized expert prefill path. In the
retained LIE-Q2 executor, IQ2 gate/up plus Q2 down at hidden2560/FF640 select
compact padded expert buckets, paired IQ2 F16 WMMA with fused SwiGLU, scaled
activation rows and the specialized Q2 down kernel. They bypass generic MMQ.
GLM's hidden4096/FF2048 graph still calls separate IQ2 MMQs, materializes both
outputs, applies its clamp10 SwiGLU and calls generic Q2 MMQ. Reusing formats
and low-level arithmetic alone was an incomplete application of the requested
LIE/Qwen-first priority. That compound path is the next implementation priority.

The retained source is the qualified owned LIE-Q2 snapshot under
`worktrees/antirez-compat-audit/.deps/gufo-q2-curve-q2`, not foreign DS4 code.
Relevant functions are `Executor::MoeExperts`, `RoutedF16GEMMKernel`,
`RoutedGatedIQ2Gemm`, `PackQ2ScaledRows` and `RoutedQ2ScaledGemm`.
The original Q2 launchers require logical640/physical768; GLM requires2048/2048.
The paired Qwen epilogue also lacks GLM's gate/up clamp. Both differences need
explicit adaptation and original-model quality checks. F16 activation packing
must be reported as a numerical change, not merely a scheduling optimization.
The C17 graph, stream/resource ownership, routing weights, ordered expert sum
and persistent GLM state remain LIE's responsibility.

## Format clarification

The Qwen Q2 AR reference has96 IQ2_XXS gate/up tensors and48 Q2_K down tensors.
Its two stored Q4_K gate/up tensors belong to the unused MTP predictor. The
GLM model actually uses Q4_K for Q/K in its34 KDA layers, hence68 prefill
invocations. Historical profiler categories named `Qwen Q4 MMQ/vectors`
describe the imported numerical module, not Qwen AR's tensor quantization.
No GLM or Qwen weights are converted. See the
[Qwen format contract](Q2-FORMAT-CONTRACT.md) and GLM's role definitions.

## Bounded generic-MMQ grid experiment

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
