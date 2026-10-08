<!-- SPDX-License-Identifier: MIT -->
# Actual Flash execution and excessive latency

This is the retained initial trace. Its decode-selector omission is subsequently
corrected and measured:33.923→13.687 seconds for the same128 decode steps,
with identical generated IDs. The full new evidence and remaining costs are in
[the decode selection follow-up](GLM53-DECODE-INDEX.md); the original values
below remain unchanged as the control.

The unchanged optimized GLM5.3-Flash executable now completes one original-weight
2048-token prefill and 128 greedy decode steps on the owner-reserved .155.
An installed ROCm trace confirms that the Qwen vector/MMQ paths are actually
executed. It also identifies an integration omission: the parallel DSA selector
is connected to prefill, while decode still calls the original one-thread scan.
That scan accounts for 61.403% of the decode kernel sum. Functional success and
component qualification did not establish an efficient complete model.

This is attribution on .155, not a new .157 performance baseline or a comparison
between model throughputs. All quantities below come from the original 2048
physical IDs SHA622f01dc, chunk2048, context4096, C1, Low/greedy, TG128,
warmups0/repetitions1/cacheOFF. No token padding, output suppression, new
benchmark tool or numerical change is introduced. The profiler is installed
ROCm SDK1.1.0/HIP7.2.0, enabled only in the existing benchmark child.
[Frozen trace plan](../config/glm53-runtime-trace-155-r1-plan.json).

## Separate admission, prefill and decode

| Completed job scope | Unprofiled functional run | Instrumented diagnostic |
|---|---:|---:|
| Executor prefill, s |17.809817879|17.905032629|
| Executor decode, s |32.029699861|33.923036786|
| First confirmed token, s |118.968188444|21.686326953|
| Complete core wall, s |151.950778855|56.841897882|
| Wall minus PP/TG, s |102.111261115|5.013828467|

The binary and all runtime/numerical sources are identical between these runs;
all 128 generated IDs are byte-identical. This is not an optimization result.
The second run has a different OS weight-page history despite warmups0 and
disabled prefix/KV cache. Do not reinterpret it as a warmed canonical benchmark
or reset/rewrite the earlier observation.

The unchanged common core measures PP/TG around completed executor calls.
Sequence creation is outside those intervals: it opens/maps the original
96.5GB file, initializes HIP, registers the entire original mapping and
allocates/zeros the session/workspace. In the trace, hipHostRegister takes
3.197016232s; 188 allocations and their initialization are also visible.
The earlier 102.111s admission/client remainder has no saved HIP/I/O attribution,
so cold page faults or USB reads remain an inference, not a measured breakdown.
Admission cost explains neither the 17.8s executor prefill nor the 32s decode.
[Unprofiled full-model receipt](../config/glm53-optimized-model-functional-qualification.json).

## Runtime dispatch coverage

| Projection family | Actual prefill calls | Actual decode calls per token |
|---|---:|---:|
| Qwen Q8 MMQ, including per-head projections |371|0|
| Qwen Q8 vectors, including final vocabulary head |1|440|
| Qwen Q4 grouped/vector Q/K |68|68|
| Routed IQ2 gate/up |84|84|
| Routed Q2 down |42|42|
| Original Q8 K128 groups |68|0|
| Original BF16 grouped mHC/indexer |112|0|
| Original F32 grouped router |42|0|
| Original BF16/F32 vectors |0|176|
| Total |788|810|

The 22 BF16 index-query/index-weight projections are causally omitted at or
below2048 and present on decode from2049 onward. The measured total is103680
decode projection invocations across128 steps. The 34 KDA and11 DSA layer
operators repeat exactly as expected. Device-routed expert gate/up/down execute
without intermediate host route reads. One batch embedding and128 single-token
embeddings exclude the old token-wise prefill graph in this execution.

The exact catalog offsets and phase identities remain separately checked by
the retained native binding fixture. A profiler kernel name/count is evidence
of branch execution, not an independent check of every original tensor offset,
all persistent state bytes or broad quality. [Projection contract](GLM53-PROJECTION-COVERAGE.md).

## Prefill costs

| Kernel family | Calls | GPU kernel sum, s | Share |
|---|---:|---:|---:|
| DSA paired latent attention |11|4.031770|22.577%|
| Routed Q2 down MMQ |42|3.261420|18.263%|
| Routed IQ2 gate/up MMQ |84|2.478675|13.880%|
| Original BF16 groups |112|2.195365|12.294%|
| Flash KDA prepare/recurrence/output |102|1.448928|8.114%|
| Qwen Q8 MMQ |371|1.173836|6.573%|
| Original Q8 K128 groups |68|0.920859|5.157%|
| Original F32 router groups |42|0.762553|4.270%|

DSA attention retains the original F32 ascending512 dot and ascending selected
sum. Adjacent lanes traverse different1024-byte latent rows while the coordinate
loop is serial; paired heads share each load but do not create tiled attention.
This is a measured major cost, not missing Q8/IQ2 projection dispatch.

The routed MMQ launcher reserves256 column CTAs for each of288 expert banks
at16384 assignments/tile64. The trace verifies the normalized grid:
gate/up32×256×288 and down64×256×288, totaling396361728 workgroups over126
launches. These are launched groups, not useful matrix tiles or measured wasted
cycles. The selected kernel loops over each actual expert bound; most groups
can exit without doing matrix arithmetic. A tighter or compact grid is a
plausible candidate, but the inherited source explicitly reports that a prior
grid clamp did not improve its workload. Only a new GLM measurement can decide.
No mandatory correctness error or projected speedup is assigned to this grid.

BF16 mHC/indexer and Q8 K128 use correct original-format grouped arithmetic;
they do not use the optimized Qwen matrix consumer. The first BF16 dispatch is
an outlier at1.280807s; the median across112 heterogeneous calls is7.837860ms.
The raw outlier stays included. These paths require better tiling/reuse while
preserving their F32 activation/arithmetic contract, not implicit narrowing.

The prefill trace contains2772 dispatches,17.857774s busy union in a17.903385s
span, with45.611588ms gaps (99.745% busy). There is no per-projection stream
wait: three API waits start after the batch embedding, at scope drain and the
two completed frontier reads. More reactive callbacks cannot recover the time
spent inside these long-running kernels.

## Decode costs and connected-path omission

| Kernel family | Calls over128 steps | GPU kernel sum, s | Share |
|---|---:|---:|---:|
| DSA one-thread selection |1408|19.890510|61.403%|
| Qwen Q8 vectors |56320|4.302774|13.283%|
| Original BF16/F32 vectors |22528|2.305330|7.117%|
| Routed IQ2 vectors |10752|1.556280|4.804%|
| DSA latent attention |1408|0.947216|2.924%|
| Qwen Q4 vectors |8704|0.905994|2.797%|
| Routed Q2 vectors |5376|0.583810|1.802%|

session.c calls lie_glm53_gpu_index during decode. That entry launches
index_scores and index_select, the latter as exactly one workgroup containing
one thread. At2049 tokens the pool already contains512 rows; selection performs
512 successive full scans, even though all512 groups are selected. Every
generated token repeats this in11 DSA layers. Median selection time is13.181150ms
per layer; one1.326983s outlier is retained. The parallel stable/signed top512
implementation already exists and has component qualification, but its batch
entry is not called from decode. Connecting it is the first corrective step;
the unchanged scalar entry must remain the control.

The slower original index-score body contributes only45.477514ms/0.140% of
decode kernel time in this context. Parallel score reuse is secondary to the
selector, even though both paths are source-level reuse opportunities.
The original BF16/F32 vector fallback is present by design for176 projections
per step; it is not a silent quantized expert fallback. route_top8 is also
serial and has2320 private scratch bytes in this trace, but its total652.071700ms
is far smaller than DSA selection. CPU greedy scan/logit publication and native
reactive scheduling are not responsible for the19.9s selector cost.

Decode has324095 dispatches including runtime fill/copy kernels. Busy union is
32.387936s in33.923502s, with1.535566s gaps (95.473% busy); summed durations
contain5.488766ms overlap. GPU gaps are not isolated CPU scheduling time.
API waits overlap device execution and must not be added to kernel durations.
There are three intended waits per decoded frontier (scope, fault, logits),
plus close; intermediate expert route D2H waits are absent. Reactive scheduling
can address launch/credit/admission gaps or concurrency, but does not parallelize
a one-thread GPU algorithm.

## Corrective order and acceptance

1. Connect the already-qualified parallel selector to decode, preserving exact
   signed-score ordering, lower-ID ties, nonfinite fallback and scalar control.
2. Measure a tighter/compact routed MMQ policy with the actual288-bank GLM
   routing. Retain unchanged arithmetic and expert permutation/output checks.
3. Tile DSA attention loads/dots. Any changed accumulation association requires
   full output/state and actual-model quality checks; paired loads alone are
   insufficient.
4. Improve original BF16 mHC/indexer and K128/router groups using the measured
   role shapes. Keep original F32 arithmetic and final publication boundaries.
5. Treat persistent registration/session reuse as a separate admission-latency
   problem, not a PP/TG improvement. Respect model/sequence ownership and fit.

The ordered references remain LIE/Qwen → independently pinned Gufo/DeepSeek →
kyuz0's Flash-only gaps. The current generic matrix composition does not inherit
all later Qwen fused/compact consumers merely because its numerical templates
are reused. No weight requantization or ordinary GLM engine is substituted.

Qualification must use new candidates only, the existing lie-bench contract,
and retained controls. Canonical comparative performance remains on .157 after
fresh specific coordination. The existing .157 PP8.885479/TG3.775221 sample is
the old partial graph, not this full optimized graph. Qwen's saved rates and
other engine baselines must not be divided into these .155 diagnostic rates.
The user-reported gap remains unresolved; it is not explained away by model
size or hardware. The selector omission and measured kernel costs give concrete
places to correct and then test.

The actual trace command/runner and independent closure exit0; CPU peak94.125°C.
All collected hashes/model stat fields verify; original lease52/110474256 is
free, own processes/groups retired, global KFD empty. Release14:19:22.881019 UTC,
independent closure14:20:31.420438 UTC; all four peers notified, no confirmation
requested on the owner-reserved .155. Other-host intents remain absent.
One instrumented sequence with identical output IDs does not qualify independent
quality, all persistent state, cancellation/fault retirement or long-context fit.

[Complete attribution with resources and raw hashes](../config/glm53-runtime-attribution-155-r1.json),
[offline analyzer](../tools/analyze-glm53-runtime-trace.py),
[stage plot](figures/glm53-runtime-attribution-155-r1.png).
