<!-- SPDX-License-Identifier: MIT -->
# Single-query sparse attention — R431 negative component result

Decision: retain the private one-query candidate as negative evidence. Its
complete operator is slower than native four-query packing in every measured
case and both ABBA pairs. Keep selected R420 unchanged. This is attention
packing, separate from R420's accepted four-query **indexer** reuse; the indexer
improvement is not reverted. No new model throughput or quality is qualified.

## Actual numerical and runtime qualification

The frozen23-record fixture and independent review exit0. All101,117,952 output
elements are checked, with full FP64 numerical cases and first/middle/final-row
witnesses for timed2048-row cases. Exact own replay, final-four-query-group
ownership, input/guard integrity, eight refusal cases per record and three
changed-input graph replays pass. Graphs bind both actual functions and all ten
arguments. Both loaded code images match their complete retained storage:

| Role | Bytes | SHA256 |
|---|---:|---|
| Native four-query | 604904 | ab5dbe1f5d59c0d24e2b541556f7c5924b2969f9f611762ca4d09d0148d3f528 |
| Private one-query | 152424 | d9c8c60f1adf7715e5a608e2972fced802b8a1d21131d1bc8cc071bacd2075fc |

Declared tolerance is unchanged from the frozen plan. Maximum paired absolute
difference is0.00009852275252342224. Maximum native and candidate FP64 absolute
errors are both0.0001352337254199032. Saved C++ FP64 witnesses are independently
checked by the Python formula within1e-11; reported witness-relative maxima
remain the original saved values. This is component tolerance qualification,
not bit identity, original-F32 fidelity or model/task quality. No storage width,
model file or existing fragment conversion is changed.

## Complete operator latency

Same resident synthetic Q/K/V operands and2048 rows in both arms. Actual-mask
cases use the complete R428 ordinal0 mask at each depth; identical-mask cases
price the unfavorable reuse envelope. Each cell retains four warmups and two
ABBA blocks: four measured samples per arm, with every slow sample included.
Device-event times include the entire kernel's compaction, K/V and output work.
Completed wall times and all96 samples, including32 warmups, are also retained.
Transfers, FP64 checks and archive writing are outside operator time. These are
component milliseconds, not model PP/TG, full corpus walks or concurrency rates.

Positive latency delta means slower:

| Depth | Mask | Native4 ms | Private1 ms | Latency delta | Candidate-faster pairs |
|---:|---|---:|---:|---:|---:|
| 8K | Actual ordinal0 | 10.360222 | 14.977672 | +44.5690% | 0/2 |
| 32K | Actual ordinal0 | 14.053176 | 16.895573 | +20.2260% | 0/2 |
| 128K | Actual ordinal0 | 17.402249 | 17.824238 | +2.4249% | 0/2 |
| 256K | Actual ordinal0 | 16.471544 | 17.439328 | +5.8755% | 0/2 |
| 8K | Identical | 5.999665 | 15.118629 | +151.9912% | 0/2 |
| 32K | Identical | 6.016524 | 15.078840 | +150.6238% | 0/2 |
| 128K | Identical | 6.182040 | 13.403113 | +116.8073% | 0/2 |
| 256K | Identical | 6.313807 | 13.523590 | +114.1907% | 0/2 |

At128K, individual paired deltas are+2.3373% and+2.5125%. Every other actual
cell is also slower in both pairs; neither a context cutoff nor a tiny-gain
exception admits this candidate. [All means, ranges and pairs](ATTENTION-SINGLE-QUERY-R431-TIMES.csv).
[All device/wall samples](ATTENTION-SINGLE-QUERY-R431-SAMPLES.csv).

R428's lower source WMMA counts and R429's lower static VGPR/LDS allocation did
not yield lower latency. The candidate also increases logical K/V requests and
CTA count. This experiment attributes the total difference to the query-packing
change; it does not isolate matrix, memory, occupancy or compaction shares.
Logical requests are not measured physical DRAM bytes, and no physical-bandwidth
ceiling or saturation claim follows. Retain this result's exact synthetic
operand/mask/shape scope, rather than treating it as a universal algorithm veto.

The next investigation should price ways to reduce work while keeping native
K/V reuse, and the smaller two-query tradeoff, on the exact observed masks.
Another source-work reduction still needs numerical and complete-latency gates;
no new variant or model window is admitted here. Broader fixed-path work and
the2300PP/37ordinary-AR targets remain open; MTP optimization stays paused.

## Exact closure, collection and replay

Plan `3d34ca00a62a68d9e6139f19dd08bab8fbb97a9e1afe5884b462e3e9294e794b`;
admitted2026-10-27T00:43:28.322477Z, supervisor113925/start46297258;
released00:43:54.859135Z. Fixture, remote review, SSH/keeper and foreground
driver exit0; foreground33.028s. Observed CPU/GPU peaks69.625/59C.

Strong:
`9a76e76a4e37c3450a55db328c60767588cfa026f4229f98dcf109d58b28bd7e`.
Release:
`d2e5c2f4d8bd4bbf84ef60e10adcc6837c5e5ed5f156d86be6f3e78919a71f03`.
All30 artifact hashes and the exact unchanged local CPU replay pass. Two external
scans confirm owned identities/groups absent, KFD empty, unchanged model metadata
and the exact registry release tail. Ports were not part of this synthetic scope.
Leases=[]/owner-waived-five-fds; no waived-lock operation or future grant.

The1,086,929,404-byte raw archive is fully retained. Its first post-release
stream hit the900s transport deadline after541,511,680bytes. A CPU-only stable
archive reproduced that prefix exactly; three SHA-verified ranges transferred
the remaining39,835,733bytes. Full compressed archive581,347,413bytes, SHA256
`5ea3ba41ffaf0626864119c34174bf56f2531d6529b205eefe7afa04bc84f852`.
The initial resumed extractor lacked an import; its exit1 is retained, and the
corrected extraction/hash/external-check path exits0. No GPU command was rerun,
and no numerical output or frozen reviewer was edited. Transport failures are separate
from the successful workload. Final local replay exits0 and stays below98C.

[Result receipt](../../../../../development/validation/qwen-attention-single-query-component-2026-10-27.json).
[Frozen scope](ATTENTION-SINGLE-QUERY-R431-PLAN.md).
Evidence:
`evidence/q2-ar-prefill-recovery-20261019/r431-attention-single-query-component`.
