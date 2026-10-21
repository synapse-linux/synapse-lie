<!-- SPDX-License-Identifier: MIT -->
# BF16 row-cache-first comparison through128K

R210 implements one intervention supported by the [R209 reader-service audit](ROW-SERVICE.md):
recover existing BF16/160 cache hits before publishing a large gather's sorted
misses to workers. **All 512 original-model jobs and independent review pass.
The candidate remains default OFF: matched PP/AR results are mixed.**

![All measured depth cells and separate cache observations](ROW-CACHE-FIRST-128K.svg)

## Measured result and selection

Rates are physical work divided by summed phase time, with two uninstrumented
samples per arm and depth. The two complete declared warmup walks and both TG1
observer walks are retained separately. No slow sample is excluded.

| Physical depth | Control PP | Cache-first PP | Change | Control AR | Cache-first AR | Change |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 898.173 | 1049.846 | +16.887% | 27.7175 | 27.7661 | +0.175% |
| 8K | 739.271 | 765.507 | +3.549% | 27.3761 | 27.7229 | +1.267% |
| 16K | 862.429 | 686.198 | -20.434% | 27.7207 | 27.6897 | -0.112% |
| 32K | 782.465 | 788.387 | +0.757% | 27.2870 | 27.5484 | +0.958% |
| 64K | 783.429 | 786.709 | +0.419% | 27.1416 | 27.2392 | +0.360% |
| 128K | 695.933 | 692.807 | -0.449% | 26.4228 | 26.5857 | +0.616% |

[All 64 depth cells, individual samples and adjacent-pair signs](ROW-CACHE-FIRST-128K.csv).
PP has 37 positive and 27 negative cells; only 11 have both adjacent comparisons
positive, while 19 have both negative. Observed arm ranges overlap in 54 cells;
three candidate ranges are above the controls and seven below. These ranges
are not confidence intervals. Both candidate samples at 16K are below both
controls. AR has 18 positive and 46 negative cells; 36 depths have both adjacent
comparisons negative. The largest observed AR decrease is -6.928% at 10K.

The 2K controls are 874.940/922.673 PP and candidates 1034.701/1065.442 PP.
Both arms remain well below the historical 1587-class observation. This window
does not demonstrate recovery of that value or a permanent numerical-kernel
regression: the same current numerical module is used throughout, and reader
service remains variable. Positive cells stay in the record, but cannot justify
a global default or a context selector fitted to one ABBA window. A prefill-only
source change can also change cache contents seen by subsequent decode; the AR
guard is therefore retained despite unchanged numerical decode dispatch.

## What the cache observations establish

Across the two separate TG1 observer walks, cache hits increase from 7108/2049247
to 12040/2049247 requests: **0.346859% to 0.587533%**, or 0.240674 percentage
points. This avoids 4932 encoded reads, 1,578,240 logical bytes. The counters
include intervening small AR requests up to the final large completion; they
are not isolated prefill hits or measured physical storage traffic.

Summed submission time increases from 152.284 to 157.694 ms across 64 large
gathers. The whole PP clock already includes that submission work. The observer's
sum from submission start to readiness is 56.336 versus 31.605 seconds, but one
observer per arm cannot establish that difference as the cache policy's causal
speedup or substitute for the uninstrumented ABBA result.

Two observations expose that limit particularly clearly:

- At 2K both observers have **zero hits and exactly 32,055 reads**. Reader
  service is nevertheless 1234.129 ms for control and 1736.477 ms for candidate.
  The separate uninstrumented 2K positive cannot be explained by saved reads
  in these observed first gathers.
- At 128K the observed read count changes only 31,931 to 31,858, while reader
  service changes 1882.115 to 4.763 ms. The throughput comparison at that depth
  is instead -0.449% PP. Process/cache/filesystem history remains a separate
  explanation to test; these observations are not interchangeable experiments.

[All 128 observer rows](ROW-CACHE-FIRST-READINESS-128K.csv) retain submission,
readiness, waits, copies and exact counters. The mechanism works as designed,
but its limited reuse does not resolve the dominant read-service variance.

## Candidate and invariant boundaries

`src/row_reader.c` keeps the original large-gather control. A private qualification
build with `LIE_ROW_CACHE_FIRST_DIAGNOSTIC=1` additionally accepts the latched
`LIE_DIAG_ROW_CACHE_FIRST=1` selector. Production builds omit this selector.
Only BF16/160 readers with a nonempty cache can select the candidate; small
requests and other representations retain their original behavior.

After deduplication, the candidate probes existing cache entries and decodes hits
into the already borrowed output. It compacts the misses in place, sorts those
misses and publishes them to the existing bounded pool. A busy entry remains a
miss; no cache lock is waited on. Duplicate outputs still copy from their exact
original output index during completion. The request remains protected by the
existing mutex and generation/output lifetime until collection or retirement.

No cache capacity, allocation class, file encoding, numerical module or model
weight changes. New hits can change subsequent cache contents; this is part of
the measured policy and may affect later requests. Capturing hits earlier also
adds work to submission, which must be counted rather than hidden in a shorter
submitted-to-ready interval.

The core's checkpoint PP clock begins after restoring the exact prefix, before
remaining prompt preparation. Its end is before checkpoint capture. The same
core/benchmark objects are retained in both arms; the new submission work is
inside this enclosing PP interval. The separate observer records submission,
reader-service and wait-call durations. Its counter deltas include any small
decode requests since the previous large completion, explicitly not isolated
prefill hits.

## Completed CPU/build evidence

- Six focused CTest cases and the same six with ASan/UBSan pass. The synthetic
  collision fixture saves1024 of2048 reads with exact full BF16-to-F32 bits,
  duplicates/tails/guards, both one and eight workers, latched selection,
  nonmatching-format fallback, cache-only completion, rejected overlapping
  output, independent ticket progress, cancellation, EIO, EINTR and short reads.
- All64 depths of retained native R207 output data pass the new walk checker.
  Eight mocked command contracts and15 malformed command/observer controls pass
  or reject as required. The initial argument-count assertion fails locally;
  its pre-freeze correction and actual exit1 remain retained.
- The actual frozen stage roundtrip, both masked executable preflights and18
  malformed plan/stage controls pass. These checks start no GPU workload.
- Bench and server both resolve `row_reader.c.o` from the replaced shared owner
  archive. The root archive copy is updated too; all other archive members and
  parent inputs remain unchanged. The full numerical HIP module is byte-identical
  to R205/R207. The throughput binary has no observer wrappers; a distinct
  observation binary is used for diagnostics only.

[Portable current record](../../../../../development/validation/qwen-row-cache-first-2026-10-22.json).
Raw local evidence is retained under
`evidence/q2-ar-prefill-recovery-20261019/r210-row-cache-first/`.

## Frozen model comparison and completed checks

Plan SHA256 `a025ee369c08dc867b4a37a9ce431bb3b53b7d7d65c893516626833398015bf1`:
canonical `synapse-lie-bench --suite corpus-walk-core`, unchanged
`core-corpus-walk-v2`,64 physical depths2048..131072 in2048 steps,
PP2048/chunk2048/TG128, C1 AR/noMTP, RAM0/liveOFF/SSD0,
ctx262273/YARN2 and identical exact-prefix snapshots.

Two declared full-process warmups precede four measured ABBA walks; two separate
TG1 observer walks follow. This is512 original-model jobs, of which256 are
throughput measurements. Every output is compared with the native R207 witness;
all slow/negative samples stay in the report. No task-quality gate is claimed.
CPU98C,1200s per throughput command,900s per observer,7200s whole window.
Standing original-five-FD/GLM-off waivers retain live boot/registry/KFD/modelstat/
memory/thermal checks and bounded owned-process retirement; no held-FD claim.

- [x] Implement the bounded diagnostic and qualify its CPU contracts.
- [x] Bind the actual shared bench/server reader and unchanged numerical module.
- [x] Validate the frozen runner/checker and admit the single model window.
- [x] Complete all eight walks and independent review.
- [x] Collect/hash, replay, verify strong closure/release and two external scans.
- [x] Publish every128K depth cell; retain the diagnostic with production OFF.

Both masked preflights, all eight model commands, the frozen reviewer, launcher
and independent CPU replay exit0. All80 collection hashes verify; every physical
input and native output witness matches. CPU peak87.375C and GPU peak88C; no
thermal/tuning intervention. Two independent external scans find no owned PID/
process group or KFD client, and model metadata and released registry tail match.
The owner-waived FD policy is preserved; no held/released-lock claim is made.

- Strong closure: `17afbaf27f04c91ca10f37d916bf132e0949c566bf71732725244385fc0385ce`.
- Release: `669bddbc25d24b013011fb2dae0ce4a75d36ce03b6a10118c5a7a69e2ac20cc4`.

No active job or future admission follows from this completed experiment.

Existing R02/P05 and the16 proposal families remain open. This mechanism cannot
avoid first-in-prompt rows, which remain most of each chunk's row requests.
The [deeper offline audit](READINESS-DEEP-AUDIT.md) further limits expectations:
its serial address replay changes avoided reads by only0.242percentage points;
parallel completions and intervening AR requests are not modeled. The live
observers corroborate the small hit opportunity, while the matched model
comparison prevents promoting it as a global throughput improvement.
Filesystem/device/decompression/scheduling discrimination and the other dominant
GPU paths remain required work toward the overall optimization objective.
