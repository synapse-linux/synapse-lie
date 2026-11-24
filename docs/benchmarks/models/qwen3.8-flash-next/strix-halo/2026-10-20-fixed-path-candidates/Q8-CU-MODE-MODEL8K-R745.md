<!-- SPDX-License-Identifier: MIT -->
# R745-r2: original-model Q8 CU-mode test complete

The small ordinary-AR improvement is positive in both whole-curve orders.
Retain it without a minimum-gain floor. This does not establish a large speedup,
long-context qualification, statistical significance or normal default admission.
The canonical numerical body and precision remain unchanged.

| Context | Native PP tok/s | CU PP tok/s | PP change | Native AR tok/s | CU AR tok/s | AR change |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 1713.917 | 1715.584 | +0.097303% | 27.7572 | 27.7820 | +0.089514% |
| 4K | 1609.880 | 1608.285 | -0.099070% | 27.7572 | 27.7803 | +0.083252% |
| 6K | 1583.228 | 1583.251 | +0.001416% | 27.7772 | 27.7986 | +0.076820% |
| 8K | 1578.103 | 1579.814 | +0.108390% | 27.7825 | 27.7960 | +0.048548% |
| Aggregate | 1619.488 | 1619.912 | +0.026170% | 27.7685 | 27.7892 | +0.074536% |

Whole-curve AR AB/BA: +0.138678% /
+0.010531%. PP AB/BA:
-0.008082% / +0.060430%.
All four mean AR contexts improve, but two of eight individual AR order cells
lose. PP is an unchanged-dispatch guard with opposing order signs. All24
unprofiled frontier samples, including eight predeclared process warmups,
and all signed order cells remain. Rates use total physical tokens divided by
summed integer phase times; warmups and profiles are excluded from rate means.

## What actually ran

Eight commands: two8K diagnostic rocprof traces, two full process warmups and
four unprofiled ABBA walks. Original Qwen Q2, shared C17 core, same saved R744
captured bench SHA `7d03d7ef86f30a40b21b8cf1b29316e70da9000dd0ca7caa68d81eedd610d167` in both arms; only
`LIE_DIAG_Q8_CU_MODE=0/1` changes. The actual `synapse-lie-bench` corpus-walk
protocol is unchanged: C1 ordinary AR/noMTP, PP2048/chunk2048/TG128,
physical2K/4K/6K/8K, capacity262273/Yarn2, RAM0/liveOFF/SSD0/restoreauto,
same original physical IDs and temporary snapshots. Each measured PP value
times one new2048-token chunk at that accumulated context, not a full prompt
re-prefill or a cached-prefix throughput figure. All24 complete128-ID streams
match the retained selected reference. This is not a task-quality evaluation.

Both profiles prove48 target decode calls:36 M16384 and12 M13312, K2560,
block64/one output row. OFF uses native48/CU0, ON native0/CU48. Prefill uses
neither target, and all other normalized prefill/decode counts and geometries
match. Both complete selected native/private loaded images are verified;
this is not a complete runtime-module census. R744 linked bench/server/captured
with13 actual host/sanitizer/key CTests; this scope measures the captured bench,
not HTTP or concurrent serving. All original numerical archives remain exact.

## Diagnostic timing, separate from throughput

At8K the48 profiled target intervals total 8.768576ms
native versus 8.707939ms CU,
delta -60637ns. Other decode kernels total
+10535ns; decode kernel/span deltas
are -50102/-94688ns. Prefill kernel/span deltas are +6617363/+6670925ns.
The full signed kernel/union/span/gap/overlap ledger closes with zero residual.
Every target interval and per-kernel signed delta is published. These two
instrumented one-step traces are attribution evidence, not PP/TG rate samples,
an achieved-bandwidth measurement or proof of a hardware cause.

## Verification and preserved failures

Both masked preflights, all eight model commands, every per-case gate and final
frozen review exit0. All147 collected hashes and exact saved CPU replay pass.
The initial local replay compared Python integer map keys with their JSON
string keys and failed; that failure and its exact eight-key diagnosis remain.
Replaying the remote CLI's same JSON serialization makes every key/value equal.
No frozen reviewer assertion, saved result or measurement was edited.

Earlier R745-r1 was withdrawn before stage because its old launcher placed a
160803-byte runner in one SSH argument. R2 uses the already qualified streaming
transport with the exact same numerical artifacts. Local draft hash/size and
missing-runtime preflight failures remain; local method identity is explicitly
simulated, while both actual remote masked preflights pass. CPU method tests
exercise211 refusals and22 fresh-state refusals,24 unchanged ownership helpers,
archive roundtrip and actual nonzero child-exit preservation. No GPU retry or
candidate rebuild was needed for the local replay serialization correction.

Elapsed driver 264.153s; sampled CPU/GPU peaks 81.375/76.000C,
CPU bound100C. Strong closure and release pass. Two external scans verify owned
PID/start/groups absent, KFD empty, unchanged boot/model metadata and exact
registry/receipt links. Owner-waived leases=[]/ports=[]; no waived-lock or
port-scan claim. No owned job, waiter, reservation or future grant remains.
No model payload hash, conversion, install, tuning, cleanup, deployment or merge.

Normal R718 remains selected; MTP optimization stays paused. The remaining
gate for this positive is the same supported AR path through256K and then
automatic normal delivery when qualified. Broader PP2300/AR37 remains open.

Plan `4eb3ee7035428f5f1f385a247567e2a9e13e04a58c9ebd136118efae31dc2bbf`.
Strong `494dde42fd625093e4768acab18297264c1b6713aa94ff9625011405303e1f14`.
Release `290b2a3a4dca7ddfbe35943494f6fa2c0bf531ff86bbfa812fc8d9f4eb5fe93a` at `2026-11-05T17:07:04.625025+00:00`.

[Every measured and warmup sample](Q8-CU-MODE-MODEL8K-R745-SAMPLES.CSV).
[All context/order cells](Q8-CU-MODE-MODEL8K-R745-ORDERS.CSV).
[Every profiled target interval](Q8-CU-MODE-MODEL8K-R745-PROFILE-CALLS.CSV).
[All signed profiled kernels](Q8-CU-MODE-MODEL8K-R745-PROFILE-KERNELS.CSV).
[Prior full operator qualification](Q8-CU-MODE-COMPONENT-R743.md).
