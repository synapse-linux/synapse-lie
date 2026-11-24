<!-- SPDX-License-Identifier: MIT -->
# R292: complete original-model read association through 16K

The corrected observer and independent CPU audit pass. All **255,240 prefill
read calls** match native thread, FD, offset, count, result and enclosing time
brackets. The complete capture contains270,387 selected reads, including15,147
outside the eight prefill preparations. Program-recursion misses, syscall-hook
misses, recorder errors and dropped records are all zero. The frozen review,
34 artifact hashes and external process/group/BPF retirement pass.

This particular execution **does not reproduce the long read-service stall**.
Preparation takes11.912–14.398ms; the core's exposed dependency wait is2.636–3.691ms.
No captured stack contains `folio_wait_bit_common`. The earlier R285 slow capture
contains page-lock waits, with its original13-call coverage defect retained;
R290's observer failure also remains unchanged. This establishes a different
observed service condition, not a causal explanation of the history change or
a throughput gain from modifying the observer.

## Scope and complete timing table

One original Qwen Q2 C1 AR walk, physical2K..16K in2048-token increments,
PP2048/TG128, capacity262273, prefix-retention RAM0/liveOFF/SSD0 and the same
core snapshot-carry contract. MTP stays off. R290's exact executable and all79
parent link inputs are reused; only the external observer changes. The full
numerical GPU module and all eight native128-token output witnesses agree.
The original model and host settings are unchanged; no cache eviction occurs.

These are instrumented durations, **not unprofiled performance results**. CPU
and off-CPU columns sum concurrent readers and must not be added as wall time.

| Context | Profiled PP ms | Row service ms | Core dependency wait ms | Matched reads | Read CPU sum ms | Read off-CPU sum ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 1230.039 | 14.398 | 3.691 | 32055 | 53.022 | 4.911 |
| 4K | 1307.502 | 12.798 | 2.636 | 31991 | 51.320 | 0.103 |
| 6K | 1330.167 | 12.256 | 2.866 | 31791 | 51.256 | 0.082 |
| 8K | 1345.649 | 12.201 | 3.145 | 31890 | 50.933 | 1.400 |
| 10K | 1354.326 | 12.120 | 2.687 | 31847 | 51.039 | 0.054 |
| 12K | 1362.275 | 12.119 | 2.682 | 31940 | 50.064 | 0.869 |
| 14K | 1366.174 | 11.912 | 2.834 | 31995 | 50.000 | 2.690 |
| 16K | 1375.683 | 11.916 | 2.735 | 31731 | 49.171 | 9.647 |

[Exact nanoseconds and interval unions](READ-WAIT-QUALIFIED16K.csv).

## Independent checks and limits

The offline audit replays the frozen decoder identically and independently
joins calls in each thread's chronological order. It checks recorded remote
argv/environment against the original remote root; it does not rewrite paths,
relax frozen assertions or replace the remote review. Native output/input
checks, every row-service frame and independent interval unions agree.

Matching installed-kernel GNU build ID/BTF and53,846 relocation witnesses
resolve46 of47 unique PCs. The remaining PC is explicitly unnamed. The171
short observed suspension intervals total21.797ms across all readers; their
resolved paths are preemption sites, including the instrumentation handler,
not the page-lock chain seen in R285. No raw wake event is recorded in this
execution. Private R291 qualification separately exercised sleeping/waking
reads; this fast model capture does not independently re-exercise that path.

Minimum sampled available host memory is67.971GiB and maximum CPU temperature
is77.75C. The complete model child takes62.774s, including load/finalization,
with58.096s user and35.240s system CPU. These are not isolated inference costs.
The local saved-data audit exits0 in8.075s, peak90.625C, GPU masked.

Plan `e6325a16e8fa479f7cc80ee8beb2ea23b69c765af2cb807e12aeddfacec3adfd`.
Strong `49a196b2fd2bbf2988b6601967e22e17c6d33ce0590b89672c288fe8838b1587`;
release `e273d3b8cf78b9d0e9a5462976f024a998cf9fe413989bd6cc2625fbe92e6c9d`
at2026-10-24T05:14:02.831806Z. Both external scans find no owned process/group,
BPF program/link or KFD client. Model metadata and final registry receipts
match. The standing five-FD waiver is recorded; no lock operations are claimed.

The actual-model observer qualification substep is complete for this execution.
Read-residency/completion/history causality, the asynchronous reader's256K
performance/resource envelope and non-regressing normal admission remain open.
NormalR223 remains selected; no numerical algorithm, precision or default changes.
This is not completion of R02 or the broader prefill/AR optimization goal.

[Machine-readable audit and hashes](../../../../../development/validation/qwen-read-wait-model16k-r292-2026-10-24.json).
