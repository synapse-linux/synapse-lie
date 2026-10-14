<!-- SPDX-License-Identifier: MIT -->
# Connect the parallel DSA selector to decode

The measured decode integration omission is corrected in the opt-in optimized
Flash graph. C17 DECODE now calls a checked composition of the original score
kernel and the already-qualified parallel causal selector. PREFILL, the original
scalar control, stored formats, activation arithmetic, attention and all Qwen
numerical bodies remain unchanged. No allocation, persistent state layout,
cache, public ABI or metrics field is added.

The old selector repeatedly scanned the whole pool from one GPU thread. The
existing parallel selector was previously reachable only from batched prefill.
Reusing its one-query plan preserves descending signed scores, lower-ID ties,
pool4 expansion, the final partial pool and destructive score marking. Its
non-finite fallback retains the original strict-comparison behavior. The new
entry validates every buffer's owner, size, alignment and writable aliases
before launching either kernel; both remain ordered on the session stream.

## Original-model diagnostic

One new candidate runs through the unchanged `synapse-lie-bench` on the
owner-reserved .155. The retained comparison is the earlier trace, without
rebuilding or rerunning that model control. Both use original antirez Flash Q2,
the same physical2048 IDs (SHA622f01dc), chunk2048, capacity4096, C1, Low/greedy,
TG128, warmups0/repetitions1 and cacheOFF, with the same installed ROCm tracing.

| Measured quantity | Retained original selector | New parallel selector |
|---|---:|---:|
| Completed executor prefill, seconds |17.905033|16.669541|
| Completed executor decode, seconds |33.923037|13.687074|
| DSA decode selection kernel sum, seconds |19.890510|0.046222|
| First confirmed token, seconds |21.686327|21.493657|
| Complete core job, seconds |56.841898|36.493554|
| Generated tokens |128|128, identical IDs|

The observed decode elapsed-time ratio is2.47847×, saving20.235963 seconds.
All1408 decode selections execute `partial_topk`; zero execute the old scalar
selector. Its kernel sum falls430.324× and accounts for19.844288 seconds of
the difference. The other kernel families remain close to the retained trace.
The788 prefill and810-per-token projection invocations are unchanged.

Prefill is not changed by this patch. Its observed1.235491-second reduction
must not be claimed as a prefill optimization: the earlier1.280807-second BF16
outlier does not recur. Both raw observations remain retained, including outliers.
These are single instrumented .155 diagnostics, not canonical .157 rates or a
comparison against Qwen/other models. OS page history is not controlled by
prefix-cacheOFF. The improvement here is in the GPU selection algorithm, not
additional reactive callbacks or threads.

![Measured decode and selector duration](figures/glm53-decode-index-155-r1.png)

## Verification and actual limits

The existing DSA GPU fixture adds one new-only mode, `--decode-index-only`.
All14 cases/7867 checks pass: dense/indexed and pool4 transitions, resident and
streaming selection through1048576 synthetic tokens, signed ties/non-finite
scores, complete selected-ID/score bytes, inactive cells, guards and unchanged
inputs. Late short/unaligned/aliased inputs and invalid frontiers refuse before
mutation. A separate offline check verifies all28 saved array pairs, totaling
1411436 compared bytes. Synthetic1M selection is not model context-fit evidence.

Focused native graph/lifetime CTest passes2/2 in Release and2/2 with native
ASan/UBSan/LSan. The new decode-entry failure after a2048 prefill drains and
poisons, retaining public position and all caller logits. The mixed-phase graph
requires11 parallel decode selections and no scalar decode call. These mocks
remain distinct from actual device-state/cancellation qualification.

GPU fixture, original-model child, runner, offline analysis and independent
closures all exit0. CPU peaks are63.75°C and88.125°C respectively. Model six-stat
identity, frozen333 benchmark files and selected15 vector/6 matrix files verify.
The predecessor benchmark binary is retained by reflink; existing build folders
are reused. Neither its model run nor older component cohorts are replayed.
Raw evidence remains intact; lossless committed copies reduce145355942 bytes
of profiler CSV to14901847 bytes and2822872 bytes of arrays to132106 bytes.

Final model release15:07:06.941797UTC and independent closure15:07:34.022301UTC
verify retired supervisor/child/group, global KFDempty, collection hashes and
the free original52/110474256 lease. All four final notifications succeed;
no confirmation is requested on the owner-reserved .155. No other host is used.

Identical128 output IDs qualify this patch's observed continuation against the
optimized control. They do not establish independent quality of earlier Q8_1
activation changes, all persistent GPU state, fault/cancel retirement, long
context fit or canonical .157 performance. The complete reuse goal remains open.

## Next measured costs

With the selector removed, Q8 vectors account for34.51% of decode kernel time,
original BF16/F32 vectors18.30%, routed IQ2 vectors12.29% and DSA attention7.67%.
Prefill is dominated by routed IQ2/Q2 MMQ5.901314 seconds/35.47% and DSA
attention4.020190 seconds/24.16%. The next low-arithmetic-risk hypothesis is
reducing the routed MMQ launch grid using its existing column-tile stride;
ragged/skewed/repeated expert IDs must preserve all output tiles and order.
The inherited source's earlier no-gain observation remains evidence to test
against, not a reason to promise a GLM speedup. Tiled attention and BF16/K128
work remain separate candidates with their own arithmetic/quality checks.

[Synthetic qualification](../config/glm53-decode-index-functional-qualification.json),
[original-model qualification](../config/glm53-decode-index-model-qualification.json),
[complete new runtime attribution](../config/glm53-decode-index-attribution-155-r1.json),
[retained earlier analysis](GLM53-RUNTIME-ATTRIBUTION.md),
[plot data](figures/glm53-decode-index-155-r1.csv).
