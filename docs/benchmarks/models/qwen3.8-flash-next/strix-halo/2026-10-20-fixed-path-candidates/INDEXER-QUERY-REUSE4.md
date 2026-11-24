<!-- SPDX-License-Identifier: MIT -->
# Complete indexer with four-query key reuse — R419

Private synthetic component qualification of native, selected R406 two-query
carry and four-query carry. Original F32 queries, exactly widened F16 keys,
ordered F32 expressions, causal bounds and native rank/mark are unchanged.
This result does not measure model PP/TG or select a new default.

| Context | Current two-query ms | Four-query ms | Latency change | Favorable rounds | Two-first / four-first change |
|---:|---:|---:|---:|---:|---:|
| 8192 | 0.326372 | 0.230600 | -29.345% | 12/12 | -30.551% / -28.121% |
| 32768 | 0.666120 | 0.557196 | -16.352% | 12/12 | -14.945% / -17.729% |
| 131072 | 2.304711 | 2.151931 | -6.629% | 12/12 | -5.691% / -7.557% |
| 262144 | 4.704369 | 4.506950 | -4.197% | 12/12 | -4.041% / -4.352% |

Every number includes the complete score plus original rank/mark graph.
Four depths each have two predeclared warmups and 12 measured rounds,
balanced over all six three-arm orders. Three input banks and four graph
replays give 12 complete operators per arm/event interval. All warm/slow
samples are retained. Reset, copying, canaries, checks, image capture and
archive output occur outside the HIP event intervals.

All 26 numerical cases, 41 full operand records, 164 full-array comparisons,
1008 timed-array comparisons and three changed-input graph replays pass.
Independent full-row ranking checks 437,943,310 live scores and 11,530 mask rows.
There are 472 F32/FP64 witnesses; maximum FP64 absolute residual is 6.78607997884e-06.
All score/mask bits match both controls, including causal boundaries,
empty rows, all four-query tail residues, ties, cancellation and subnormal
keys. Numerical GPU cases use the actual model ratio4; other ratios retain
only the separate CPU ownership checks and are not newly GPU-qualified.

Actual loaded storage matches all three distinct frozen expected images.
All 29 artifact hashes and the unchanged frozen full-array CPU replay pass.
The complete gzip operand/output archive stays hash-verified on .157;
metadata/images are collected locally. No local full-array archive copy
or original-model inference is claimed. Two external retirement scans pass.
CPU/GPU peaks are 84.000/60.000 C. Leases=[]/owner-waived-five-fds.

Accept preparation of the shared model path. Preserve a single arithmetic
body for two and four queries, exact current controls and native fallbacks.
Then verify actual ordinary-prefill launches and complete corpus-walk
PP2048/TG128 through256K. Synthetic operator gains are not model-throughput
gains. Selected normal R406, ordinary decode and the MTP pause remain.
No new quantization, F32 narrowing, task-quality result or bandwidth ceiling.

Plan `c124ab5d6f4614ef1f9e2b4d7bcd25ed47083471318c287030166313188a5bdc`.
Strong `7086a827e56091e8fe176636773cbc4d4d243eabc2827318a81bd01b6137f46f`; release `48dd673b741e0f50fff2639c98aa63f7ae8fae560187a73b655f9a3cd50ec8c5`.

[All 56 timing rounds](INDEXER-QUERY-REUSE4-SAMPLES.csv).
[Source, numerical and closure receipt](../../../../../development/validation/qwen-indexer-query-reuse4-component-2026-10-26.json).
