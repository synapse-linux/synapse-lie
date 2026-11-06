<!-- SPDX-License-Identifier: MIT -->
# R823 selected prefill costs at every physical context

This is local CPU analysis of the exact R757 control in the closed R785 trace.
No new model request or GPU profile is launched. All128 actual chunk2048
boundaries,213756 calls/57 names, counts, geometries and saved phase totals
reproduce. Independent endpoint integration matches the retained interval
oracle;two overlap/gap controls and eight malformed-trace controls pass.
The original R785 failed whole-window verdict remains preserved separately
from its corrected saved-data review and successful control-case review.

## Instrumented milliseconds per one2048-token prefill chunk

These are actual device kernel durations, not canonical PP rates or wall-clock
limits. Every context belongs to one continuous256K profile, not repetitions.

| Context | Routed/preparation | Dense Q8/F16 | HC | WMMA | Indexer score | Indexer mark | All kernels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 375.091 | 297.292 | 302.106 | 43.918 | 0.000 | 0.000 | 1203.555 |
| 8K | 377.299 | 297.618 | 301.075 | 127.084 | 8.366 | 2.084 | 1302.049 |
| 16K | 370.195 | 299.577 | 301.776 | 158.903 | 12.271 | 3.391 | 1332.394 |
| 32K | 372.155 | 303.382 | 302.603 | 184.017 | 20.477 | 5.480 | 1375.694 |
| 64K | 372.793 | 304.536 | 304.344 | 199.637 | 37.031 | 12.703 | 1419.226 |
| 128K | 373.910 | 305.826 | 302.019 | 218.119 | 69.830 | 32.280 | 1490.199 |
| 192K | 375.003 | 307.150 | 303.683 | 220.678 | 102.522 | 51.713 | 1549.213 |
| 256K | 387.817 | 317.661 | 310.039 | 229.175 | 140.619 | 79.073 | 1658.225 |

From8K to256K, the kernel sum increases356.175794ms. Attention/indexer explains
87.418756% of that signed increase; the complete family ledger
retains the smaller positive and negative terms. From128K to256K,indexer
score+mark alone increases117.582082ms of
168.025852ms total kernel growth
(69.978566%). WMMA changes from
218.118661 to229.174870ms. The fixed base cost remains substantial at2K:
routed375.091ms,dense297.292ms,HC302.106ms. The longest-context bottleneck and
the short-context base therefore require separate proposals.

Every complete interval and signed bridge between chunks is retained in CSV;
their spans telescope exactly to191552626518ns. Kernel sum is189823240005ns,
union189823239829ns,gap1729386689ns and overlap176ns. Context deltas preserve
kernel-overlap+gap=span with zero residual. Profile gaps are not measured
production scheduler overhead.

## Current source and logical work

The actually reached long scorer is already `IndexerQueryFloatCarry4Score`;
there is no evidence of a generic post8K fallback in this selected trace.
Its retained R757 sources match current bytes and their original inventory.
F32 queries,exact F16 key widening,the original F32 FMA/reduction tree and
stable512-block rank/mask remain the arithmetic contract. Four-query reuse
and unchanged eight-query negative variants must not be proposed again as
new unmeasured work.

For the qualified12-sparse-layer,ratio4,heads4,dim128,budget512 geometry,
enumerating all causal rows at256K gives6417260544 logical score-write bytes
and821409349632 F32 FMA terms per chunk. The budget file derives all128 rows
from the source formula and includes exact four-query key-request accounting.
These are source requests/operations, not observed DRAM traffic or a bandwidth
ceiling. No new quantization, F32 narrowing or approximate selection is proposed.
Current mark already samples a histogram window,refines exact bits and preserves
lowest-index ties; any different rank strategy needs complete score/mask and
changed-graph comparison before timing. Remaining source/ISA/physical costs
must be established before admitting a new largest-family variant.

## Correct the stale delivery pointer, preserve the earlier positive

The old summary still called the R780 private positive pending normal delivery.
The later completed normal-artifact R785 comparison has separate corrected CPU
review: PP1398.005758 to1397.635507t/s(-0.026484%,orders-0.059217/+0.006261%).
This is mixed,not a qualified normal prefill gain. The original reviewer exit1
is not relabeled as exit0. All768 raw samples and all128 cells remain retained.
The unchanged-decode AR observation is not attributed to the prefill kernel.

Using only its existing source boundary,early4K..64K PP is negative in both
orders(-0.094468/-0.040293%);late66K..256K is mixed(-0.048762/+0.019376%).
No posthoc context table is fitted. The earlier R780 private positive and
individual positive cells remain evidence;none is silently deleted or promoted.
R757 stays selected. R822 is a separate currently active selective-Q8 AR test;
this CPU analysis does not interrupt it or change its immutable inputs.

Next:complete R822 once,then use these current context costs and retained
source/ISA/priced operator records for a distinct large-family hypothesis.
R810 feature64 and R814 vector-epilogue negatives remain negatives;no unchanged
retry or unrelated new GPU window is implied. The2300PP/37AR goal remains open.

Evidence:`evidence/q2-ar-prefill-recovery-20261019/r823-selected-prefill-context-costs/`.
`analysis.json`,all per-context family/kernel/interval CSVs,
`roles-and-source-budgets.json`and`model-delivery-reconciliation.json` bind the
actual inputs,source identities,signed ledgers and preserved verdicts.
