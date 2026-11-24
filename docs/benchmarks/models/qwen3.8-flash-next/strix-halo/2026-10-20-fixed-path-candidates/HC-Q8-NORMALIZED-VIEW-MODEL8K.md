<!-- SPDX-License-Identifier: MIT -->
# Exact HC normalized view: original-model C1 through 8K

R221 completes 26 original-Qwen-Q2 jobs, frozen review, identical local CPU
replay, 83 verified hashes and independent external retirement. All physical
prompt IDs and all 128 output IDs match the retained original reference.

The same executable/module runs both arms; only the internal normalized-view
selector differs. Canonical `synapse-lie-bench --suite corpus-walk-core`,
`core-corpus-walk-v2`, PP2048/chunk2048/TG128, C1 ordinary AR, ctx262273/YARN2,
RAM0/liveOFF/SSD0 and unchanged exact carried-prefix snapshots. Two complete
process warmups precede four ABBA walks. Slow samples are retained. No minimum
gain threshold, Harbor changes, model conversion or reduced precision.

| Context | Native PP t/s | View PP t/s | PP change | Native AR t/s | View AR t/s |
|---|---:|---:|---:|---:|---:|
| 2K | 1634.830 | 1657.481 | +1.386% | 27.7348 | 27.7650 |
| 4K | 1539.309 | 1562.245 | +1.490% | 27.7460 | 27.7561 |
| 6K | 1517.049 | 1534.748 | +1.167% | 27.7575 | 27.7704 |
| 8K | 1498.949 | 1516.418 | +1.165% | 27.7129 | 27.7614 |

All eight adjacent PP pairs improve; the observed PP ranges are disjoint at
all four contexts. These are two samples per arm/cell, not confidence intervals.
AR mean changes are +0.037 to +0.175%; adjacent pairs retain negative and positive
drift. Decode dispatch and output IDs are identical; no causal AR gain is claimed.

## Actual execution and delta closure

The separate 2K/TG1 traces prove 48 actual producer/down/mixer triplets, with
the exact new loaded bodies and launch geometry. Both new functions are absent
from decode. Every other prefill count and the complete decode count map match.
The 48 old producer/mixer pairs are explicitly restored in the comparison map;
they are not removed from the work ledger.

Complete triplet time is 169.357597 to 154.148985 ms (−8.980%). Total prefill
kernel time changes 1266.270285 to 1248.452098 ms, a −17.818187 ms delta.
The target explains −15.208612 ms (85.354%); every other named kernel contributes
the remaining −2.609575 ms. The per-kernel sum closes exactly. These are separate
profiled observations, not extra throughput samples or measured bandwidth.

The production module retains all 32 original module multisets / 1,235 native
device-function occurrences, including duplicated internal names and metadata.
Only the two previously qualified bodies are added. The C17 ticket preserves
the shared half arena and fails rather than falling back on omitted F32 data.

## Closure and next gate

Strong `7a48511f16ae97d48b567854924ab493f7643236de48283eae596ceb7bf382d0`;
release `955c55cf36ebebcad53583cc1b897d46a0432067ba12dd9b1b85d9912e1816ce`.
External two owned PID/start/group scans, KFD, ports, registry and original model
metadata pass. Standing FD waiver applies without lock claims. No job or future
grant remains in this scope. Quality tasks, MTP and concurrency are not assessed.

The positive prefill result is retained. Default is still OFF until full 128K
comparison and automatic delivery qualification. The long comparison must use
the original R201 executable as control as well, covering common host handoff
overhead that a same-binary numerical screen cannot isolate. All 16 proposal
families remain open; this does not complete broader HC writeback or long attention.

[Raw points, pairs, command/trace proof and delta ledger](../../../../../development/validation/qwen-hc-q8-normalized-view-model8k-2026-10-22.json)
