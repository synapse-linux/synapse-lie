<!-- SPDX-License-Identifier: MIT -->
# R211: PLE read latency and missing filesystem pages through 128K

Status: **128 original-model jobs, frozen review and independent CPU replay pass;
34/34 collected hashes and external closure verify.** Production I/O, cache and
numerical defaults are unchanged. This closes a read-residency diagnostic in
R02, not an optimization family or a throughput target.

Of 4,082,350 observed reads, 1,309,591 of the
1,309,593 calls lasting at least 1 ms observed a missing page
immediately before `pread` (**99.999847%**).
Only 2 long calls observed every requested page resident. At 128K,
absent-page median latency is 2.477–2.686 ms, versus 0.320–0.330 us for resident
pages. The reader takes 1.571–1.599 s; the consumer actually waits 1.548–1.580 s
for readiness. This is a concrete association between the exposed prefill stall
and page-miss service, with unchanged original weights and GPU module.

![All contexts, latency cohorts and observed association](ROW-RESIDENCY-128K.svg)

[All 128 observations and exact counters](ROW-RESIDENCY-128K.csv).
[Portable evidence and build/closure identities](../../../../../development/validation/qwen-row-residency-2026-10-22.json).

## Same workload, separate filesystem histories

Two sequential identical C1 AR corpus walks use the original Qwen Q2, physical
contexts 2048..131072 by 2048, PP2048/chunk2048, TG1, ctx262273/YARN2, no MTP,
RAM0/liveOFF/SSD0 and the canonical exact-prefix snapshot contract. Each point
executes exactly 2048 new prefill tokens. Neither process flushes filesystem
pages. Native physical IDs and the first output ID match the retained R210
reference at every depth. TG1 is diagnostic; it does not qualify sustained AR.
The benchmark implementation, all production link inputs and complete HIP
module are unchanged. The private cache-first policy remains OFF.

| Context | Reader A ms | Reader B ms | Exposed A ms | Exposed B ms | Resident A | Resident B |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 11.377 | 30.794 | 0.000 | 6.432 | 100.00% | 99.09% |
| 8K | 970.195 | 710.653 | 951.253 | 690.869 | 64.57% | 72.87% |
| 16K | 1262.358 | 843.817 | 1243.611 | 824.464 | 59.23% | 67.97% |
| 32K | 951.149 | 805.067 | 931.657 | 786.014 | 66.43% | 70.60% |
| 64K | 1063.424 | 865.491 | 1044.571 | 846.754 | 62.32% | 72.06% |
| 128K | 1570.866 | 1598.964 | 1548.473 | 1580.083 | 41.65% | 35.67% |

The 2K A gather observes all 32055 requested rows' pages resident and no exposed
wait. The 2K B gather observes 293 calls with at least one missing page and 6.432 ms
exposed wait. Both use the same 32055 logical reads. Later points include up to
thousands of millisecond reads. The longest-context cells are not repetitions of
2K: they request different next chunks. Every cell, including slow ones, stays.
The curve is not monotonic in context length: A becomes faster near 80K while
file-page residency rises, then slows near 118K as residency falls. Long-context
attention cost and the row-read stall must therefore be analyzed separately.

| Pass | Read calls | Resident before | Sum service s | Sum exposed s | Missing-page calls >=1ms | Resident calls >=1ms |
|---|---:|---:|---:|---:|---:|---:|
| residency-a | 2,041,178 | 71.451% | 51.794 | 50.581 | 579,907 | 2 |
| residency-b | 2,041,172 | 64.134% | 62.282 | 61.031 | 729,684 | 0 |

These sums describe attribution across 64 distinct depths, not an aggregate
model-speed comparison. Process B has more missing pages overall despite being
second; 'later run' is not sufficient evidence that a workload is fully warm.
Within each pass, missing-call fraction and service time correlate at
0.996422/0.987722; this observational
correlation is not a randomized cache-policy experiment.

## Timing and concurrency accounting

- Calls with at least one missing page account for
  99.962600% of **summed parallel read-call wall time**.
  At least one such call is active during
  99.958811% of summed reader service.
  The disjoint resident-only/missing-only/both/no-read partition closes all 128
  intervals exactly. Cohort interval unions overlap and must not be added.
- Mean actual reads in flight is 31.814 over summed
  service. The existing pool is 32; this is neither block-device queue depth nor
  evidence that more threads will help.
- Read-bracket thread CPU totals are
  0.627668% of summed
  parallel wall brackets. This covers these calling threads only. It excludes
  asynchronous filesystem/decompression work and is not host CPU utilization.
- Known preparation precedes the consumer by about 19–22 ms at the listed 8K..128K
  points. It cannot hide 0.7–1.6 s of service. The extra delay is visible in the
  actual consumer API's readiness wait, not merely in a background reader sum.
- Source `RUSAGE_THREAD.ru_inblock` counters are retained without converting them
  into physical SSD bandwidth. The logical payload is 320 bytes/read; compressed
  extent work, readahead, block I/O and asynchronously charged work are separate.
- The observer records and accounts its before/after residency calls separately.
  Its frame output occurs after readiness and can extend the consumer return;
  that tail is retained separately from exposed row wait. There is no speed
  claim from this instrumented binary.

## Which cache and what remains unresolved

This is the **filesystem's file-page residency**, distinct from both the small
encoded-row cache and transformer KV caching. RAM0 in the benchmark controls KV
retention, not Linux file-page residency. Increasing the encoded-row cache by
itself does not make first-in-prompt table rows available; R210's same-capacity
hit harvesting saved only 0.241 percentage points and had mixed PP/AR results.

The original BF16/160 PLE table is 102,400,491,520 bytes. Prior read-only metadata
sampling found compressed 128 KiB extents; this new observation does not prove how
much latency belongs to the device, decompression, page locks or readahead. The
[Linux mincore contract](https://man7.org/linux/man-pages/man2/mincore.2.html)
provides a snapshot which can become stale immediately. The observer requires
an owned file, records real zero bits, checks the actual reader descriptor's
device/inode, maps with PROT_NONE and never faults payload, pins pages or changes
cache advice. Even so, sampling changes scheduling; it is an attribution tool.

## Next decisions in the existing roadmap

1. **R02: test the reader's buffered-access policy on the current parent.** The
   selected reader has RANDOM advice disabled. A bounded same-source NORMAL vs
   RANDOM comparison can test unwanted read amplification; retain its complete
   read/consumer cost and matched PP2048/TG128 at each depth. The historical
   DIRECT/synthetic RANDOM negative is a different envelope. It is not evidence
   that the current buffered experiment will win. No new window is admitted here.
2. **R02: price useful row residency and available preparation lead.** Preserve
   exact bytes, bounded ownership, discard/error semantics and all first-read
   costs. Request data unknown to the runtime must not be prefetched from the
   benchmark's future corpus. Larger retention must account for pressure on the
   filesystem cache instead of treating host RAM as free.
3. **P01/P05/P07 remain separate GPU work.** Q8/HC still dominate numerical AR;
   growing attention/indexer cost remains relevant at long context. Resolving
   PLE read stalls does not close those kernel families or establish 37 AR / 2300 PP.

All 16 proposal families remain open. The negative cache-first experiment and
this attribution are now measured subtasks in the same R02 family. No F32-to-F16
conversion, altered numerical kernel, model rewrite, MTP optimization or global
throughput promotion belongs to R211.

## Qualification and closure

Twelve standalone normal/ASan/UBSan checks and the same six cases per mode under
CTest pass. They cover exact BF16 bytes, page-straddling rows, known masks with
nonzero reserved bits, disabled observation, overlapping scopes, invalid
residency, original I/O errors and EOF. Fourteen malformed-record/command controls
reject. The initial sandbox LeakSanitizer/ptrace failure is retained; the full
unsandboxed sanitizer run passes. No CPU fixture is original-model evidence.

- Plan: `eb27f02d904ca035e603f886b4e1ed124823629cecaeab81b48400810fdf9d8b`.
- Diagnostic executable: `fc68cde3dbbf4775a050d02168ab1bdba0abc81db94dea5151d0f6687e5164c3`.
- Unchanged HIP module: `8e84fd136fc7fa17599bf61380e80def275ec18bcbfc22a8557435411ed5d92f`.
- Strong closure: `d289e0672a2c64052d4724b438893a4bb3f2cf7dd86392f1c57ae32bc3e405ec`.
- Release: `b5834d882225e2cc024bcb9aad6d0712905d9dbd5be4d8181950f48df1b13e52`.
- Remote peak CPU 80.000 C,
  GPU 82.000 C; no tuning.
- All 34 collection hashes, exact independent CPU replay and two external empty
  owned-process/group/KFD scans pass; original model metadata and release tail
  match. Standing owner-waived original-five-FD policy is explicit: no held/
  released-FD claim and no future grant. No owned GPU work remains.

Raw frames, scripts, logs, actual failure codes, full commands and receipts are
retained under `evidence/q2-ar-prefill-recovery-20261019/r211-row-residency/`.
The full source wrappers and decoder are in `tools/qualification/`.
