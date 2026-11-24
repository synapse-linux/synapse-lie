<!-- SPDX-License-Identifier: MIT -->
# Complete indexer with eight-query key reuse — R516

Private synthetic component qualification of native, selected R509 four-query
carry and eight-query carry. Original F32 queries, exactly widened F16 keys,
ordered F32 expressions, causal bounds and native rank/mark are unchanged.
This result does not measure model PP/TG or select a new default.

| Context | Current four-query ms | Eight-query ms | Latency change | Favorable rounds | Four-first / eight-first change |
|---:|---:|---:|---:|---:|---:|
| 8192 | 0.229092 | 0.177992 | -22.306% | 12/12 | -22.863% / -21.744% |
| 32768 | 0.565112 | 0.515567 | -8.767% | 12/12 | -6.632% / -10.851% |
| 131072 | 2.154486 | 2.086615 | -3.150% | 12/12 | -2.094% / -4.196% |
| 262144 | 4.500387 | 4.414644 | -1.905% | 12/12 | -1.589% / -2.221% |

Every number includes the complete score plus original rank/mark graph.
Four depths each have two predeclared warmups and 12 measured rounds,
balanced over all six three-arm orders. Three input banks and four graph
replays give 12 complete operators per arm/event interval. All warm/slow
samples are retained. Reset, copying, canaries, checks, image capture and
archive output occur outside the HIP event intervals.

All28numerical cases,43full operand records,172full-array comparisons,
1008 timed-array comparisons and three changed-input graph replays pass.
Independent full-row ranking checks 438,533,127 live scores and 11,539 mask rows.
There are 496 F32/FP64 witnesses; maximum FP64 absolute residual is 6.78607997884e-06.
All score/mask bits match both controls, including causal boundaries,
empty rows, all eight-query tail residues, ties, cancellation and subnormal
keys. Numerical GPU cases use the actual model ratio4; other ratios retain
only the separate CPU ownership checks and are not newly GPU-qualified.

Actual captured graphs verify all51joint argument values/5dependency edges
and153argument values/15edges for each timing context. Actual loaded storage
matches all three distinct frozen expected images.
All 29 artifact hashes and the unchanged frozen full-array CPU replay pass.
The complete gzip operand/output archive stays hash-verified on .157;
metadata/images are collected locally. No local full-array archive copy
or original-model inference is claimed. Two external retirement scans pass.
CPU/GPU peaks are 84.750/65.000 C. Leases=[]/owner-waived-five-fds.

All four contexts improve in every measured round and both order strata.
Accept separately qualified shared model preparation; preserve a single arithmetic
body for four and eight queries, exact current controls and native fallbacks.
Then verify actual ordinary-prefill launches and complete corpus-walk
PP2048/TG128 through256K. Synthetic operator gains are not model-throughput
gains. Selected normal R509, ordinary decode and the MTP pause remain.
No new quantization, F32 narrowing, task-quality result or bandwidth ceiling.

Plan `3889bd2ca7fe2b277cadaf120323fce6ff80c51a56c830c847d7b09ed3e7d0ba`.
Strong `164b4ba3827f69b1b2728d6b53401c940625626dd49679bbc54fc5ffa9243188`; release `e90ea56e4ba0c25d01b11bc7994f780651dde73e1ad64ad76105d6454289ab8b`.

[All 56 timing rounds](INDEXER-QUERY-REUSE8-R516-SAMPLES.csv).
[Source, numerical and closure receipt](../../../../../development/validation/qwen-indexer-query-reuse8-component-2026-10-28.json).
