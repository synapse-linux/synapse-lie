<!-- SPDX-License-Identifier: MIT -->
# Flash mHC decode projection

The explicit DECODE path now selects a shape-specific BF16 projection for
the original 90 mHC matrices per token, each 16384 inputs by 24 outputs.
PREFILL retains its existing batch path, including one-token tails.
This is an owned LIE specialization of the retained matvec; it changes
neither stored weights nor activation precision, lane FMA order or reduction.

The old launch places all 24 waves in three blocks. The candidate distributes
them over 24 blocks and issues four input/weight loads before consuming their
values in the original FMA order. It adds no allocation, cache or persistent
state. Owner, byte range, alignment, alias and active-map checks precede the
launch. C17 verifies both role names and the actual rank/type/dimensions.

## Measured result

All values below use the original GLM5.3-Flash antirez file, the existing
unchanged `synapse-lie-bench`, exact same 16384 input IDs, eight full 2048
chunks and 128 greedy AR steps, C1, capacity32768 and prefix cache disabled.
These are instrumented **.155 diagnostics**, not .157 performance results.
Only the new candidate ran in this window; both earlier results are retained.

| Metric | Dense-MHA parent `7ee2c74d` | Sparse parent `2c811659` | Sparse + mHC `46daff58` |
|---|---:|---:|---:|
| Prefill seconds | 139.035894 | 91.941413 | 86.899925 |
| Prefill tokens/s | 117.840 | 178.200 | 188.539 |
| Decode seconds | 13.551206 | 22.759141 | 13.214979 |
| Decode tokens/s | 9.446 | 5.624 | 9.686 |
| First-token seconds | 145.690854 | 97.312359 | 91.443066 |
| Complete job seconds | 160.623147 | 121.268772 | 106.146096 |
| Completed output tokens | 128 | 128 | 128 |

All 128 output IDs equal the immediate sparse parent. The trace confirms
11520 new mHC dispatches totaling **0.545908 seconds**, no mHC decode dispatch
in PREFILL, and all 810 logical projections per decode token. The previous
sparse trace contains four 1.343..2.392-second decode dispatches whose cause
remains unproven; none lasts at least one second in the new trace. Therefore
the complete TG difference cannot be attributed entirely to this kernel.
All durations remain in the table. The PREFILL code is identical in these
last two runs; its observed timing difference is not a prefill kernel gain.

A separate new-only GPU component comparison rotates 90 read-only mapped
BF16 matrices, 67.5 MiB, exceeding the 32 MiB cache. The full 2160 outputs
match the original matvec bit for bit and pass the unchanged independent
FP64 tolerance. One complete 90-projection timing pair gives **15.738726 ms
versus 4.883138 ms**. This is component timing, not generated tokens/s.

## Validation and boundaries

Release and native ASan/UBSan/LeakSanitizer each pass the three focused graph,
lifetime and executor tests. Graph checks include the one-token PREFILL tail,
90 new DECODE calls, both mHC failure branches, drain/poison and unchanged
public frontier/output on failure. Eleven offline trace-analyzer tests pass,
including missing dispatch and wrong-phase detection.

The first sanitizer invocation inside the traced sandbox exits8 because
LeakSanitizer cannot operate under ptrace. The native rerun passes without
suppression. Two source-archive verification failures involving installed
profiler path/symlink names are preserved; the corrected archive contains
558 relative files, and all three installed profiler hashes verify in place.
No failed GPU operation is hidden by those preparation corrections.

Both GPU child/runner commands and model analysis exit0. The component closes
at20:28:03 UTC and independently at20:28:10; the model closes at20:35:26 UTC
and independently at20:35:49. CPU peaks50.125/95C, model six-field identity is
unchanged, all artifacts verify, owned groups retire, KFD is empty and the
original .155 lease is free. The owner's exclusive .155 assignment continues.
Outgoing peer notifications fail with an MCP connection refusal; attempted
messages and persistent shared notices are retained. They are notifications
under the .155 owner assignment, not outstanding user approvals.

The prepared .157 proposal was never staged or admitted. A fresh proposal
will use the saved latest candidate with the same input/benchmark contract
after the coordination channel recovers. No remote rebuild is needed.
Whole-sequence equality here does not close broad original-model quality,
state/fault or long-context acceptance inherited from the earlier ports.

## Remaining high-impact paths

The new 16K trace spends12.567s in BF16 prefill projections,6.149s in F32
routers,10.983s in KDA,16.955s in sparse attention and17.077s in compact
experts. These are measured kernel sums, not promised recoverable time.

The kyuz0 Flash KDA prefill numerical kernels are already ported. Their
recurrence remains sequential in tokens. The reviewed Kyojin native HIP
chunk64 state/output fusion still needs its intra-chunk matrices, gate
prefix preparation and state-layout adaptation. Its BF16 rounding contract
must be checked against the retained F32 recurrence. Dense/sparse attention
dispatch inspired by Kyojin is already implemented with owned Qwen WMMA.
Wide BF16/F32 execution and the KDA chunk path remain substantive gaps;
the decode specialization does not close them.

[Machine-readable results, hashes and complete comparison](../config/glm53-hc-decode-qualification.json).
[Kyojin source map](GLM53-KYOJIN-AUDIT.md).
