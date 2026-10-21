<!-- SPDX-License-Identifier: MIT -->
# BF16 row-cache-first comparison through128K

R210 implements one intervention supported by the [R209 reader-service audit](ROW-SERVICE.md):
recover existing BF16/160 cache hits before publishing a large gather's sorted
misses to workers. **The original-model comparison is running. No performance
promotion or completed GPU qualification is claimed.**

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

## Frozen model comparison and remaining checks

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
- [ ] Complete all eight walks and independent review.
- [ ] Collect/hash, replay, verify strong closure/release and two external scans.
- [ ] Publish every128K depth cell and decide the candidate from measured results.

Existing R02/P05 and the16 proposal families remain open. This mechanism cannot
avoid first-in-prompt rows, which remain most of each chunk's row requests.
The [deeper offline audit](READINESS-DEEP-AUDIT.md) further limits expectations:
its serial address replay changes avoided reads by only0.242percentage points;
parallel completions and intervening AR requests are not modeled. That result
cannot substitute for this live comparison or predict a throughput gain.
Filesystem/device/decompression/scheduling discrimination and the other dominant
GPU paths remain required work toward the overall optimization objective.
