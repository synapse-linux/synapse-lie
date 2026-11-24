<!-- SPDX-License-Identifier: MIT -->
# PLE reader service: syscall, cache and storage audit

R209 localizes the current long PLE wait inside the file-read service path.
Across 32 original-model diagnostic points, the union of actual `pread`
intervals covers **99.9703%** of the summed submitted-to-ready interval.
The reader is not spending that second merely converting BF16 rows to F32 or
copying them to the GPU. The important remaining distinction is within the
read path: filesystem/cache service, storage latency, asynchronous decompression
and scheduling are not yet individually measured.

This is an attribution result, **not a speedup or a new throughput table**.
No numerical module, model representation, production I/O/cache policy or
benchmark implementation changes. R201 remains the selected product and the
HC parallel publication candidate remains default OFF. The existing
[complete 2K–128K unprofiled comparison](HC-MIX-PARALLEL-128K.md) remains the
performance evidence; R209 does not replace its slow samples.

![Reader service and task I/O accounting](ROW-SERVICE.svg)

## Exact scope and instrumentation

Two independent native-control processes run canonical
`synapse-lie-bench --suite corpus-walk-core`, physical prefix depths 2K..32K
by 2K, PP2048/chunk2048, C1 AR, no MTP, context262273/YARN2,
RAM0/liveOFF/SSD0 and the same exact-prefix snapshots as R207. TG1 is deliberate
for these profiles. All 32 original-model jobs, the frozen review, independent
CPU replay and external retirement pass. All native output IDs and per-depth
kernel counts match R207. No task-quality gate is run.

The observer binary SHA256 is
`239ff7da537f2c0e2e1a73b0e8b7ed91261f1c96a1b57893acab0bd58db049e7`.
All original production link inputs and the full HIP module are identical to
the parent; module SHA256
`8e84fd136fc7fa17599bf61380e80def275ec18bcbfc22a8557435411ed5d92f`.
The R208 dependency observer compiled without the new feature is byte-identical.
Link-only C17 wrappers observe the actual `pread` and BF16/160 decoder calls;
worker and cache call sites are checked by exact disassembly address ranges.
A same-name static `run` ambiguity in the initial audit remains recorded;
the corrected address audit passes before GPU admission.

Each call records monotonic wall timestamps, a thread-CPU clock bracket,
`RUSAGE_THREAD` input accounting and voluntary/involuntary context-switch deltas.
Arguments, outputs, return values and errno are preserved. Records are bounded
and written only after completion. Overlapping requests, overflow, incomplete
records or invalid clocks poison the diagnostic instead of publishing partial
results. Normal and ASan/UBSan fixtures verify bytes, errors, EOF, repeated
frames and overlap; the parser rejects seven corrupt forms. The profiling
build is not the production executable.

CPU/rusage brackets include observation overhead. The sum of 32 concurrent
workers' call durations is not the elapsed latency. The sum of read and decode
unions is also invalid because they overlap. Each point closes this partition:

    reader_service = union(all observed read/decode intervals) + remainder

Each exposed GPU dependency gap separately closes the five-part partition from
[R208](PLE-DEPENDENCY.md), with actual HIP API/copy correlation. The aggregate
reader service is 17,656.279 ms; only 3.933 ms lies outside the combined observed
call intervals. An interval union showing a read in progress does not prove
that no other worker is locking or descheduled at the same instant.

## Identical inputs have sharply different read service

Values below are milliseconds. `pread CPU` is the sum of thread-CPU brackets,
not wall latency. [All 32 rows](ROW-SERVICE.csv) retain read counts, logical
bytes, p99/max latency, context switches, gap partitions and separate CPU/GPU
copy durations.

| Context | Reader A | Reader B | Read CPU A | Read CPU B | Cache hit A / B |
|---|---:|---:|---:|---:|---:|
| 2K | 8.785 | 1007.624 | 61.602 | 217.194 | 0.000% / 0.000% |
| 4K | 7.733 | 1132.308 | 64.411 | 217.623 | 0.361% / 0.355% |
| 6K | 191.507 | 859.344 | 140.395 | 168.088 | 0.429% / 0.426% |
| 8K | 2100.329 | 17.235 | 630.200 | 49.687 | 0.322% / 0.322% |
| 16K | 78.778 | 1142.476 | 60.082 | 239.827 | 0.336% / 0.345% |
| 24K | 325.250 | 1161.791 | 69.655 | 230.090 | 0.364% / 0.364% |
| 26K | 386.728 | 933.010 | 99.703 | 218.446 | 0.314% / 0.311% |
| 32K | 250.486 | 137.826 | 73.720 | 63.423 | 0.340% / 0.340% |

For example, process A at8K returns only 10.207 MB through 31,896 reads.
Its parallel read wall sum is 66,992.6 ms, its read CPU bracket sum 630.2 ms,
and its real reader service 2,100.3 ms. There are 18,556 voluntary and169
involuntary switches in those read brackets. This is consistent with extensive
blocking inside the filesystem read path, not a CPU decoder consuming two
seconds. It does not separate disk waiting from kernel decompression work:
asynchronous filesystem workers are outside these readers' CPU accounting.
The BF16 decoder union is 2.088–6.919 ms across the observed points, often
concurrent with another worker's read. It must not be subtracted as an
independently removable latency.

The producer begins approximately30–35 ms before the measured PLE dependency
boundary. Existing preparation does overlap early GPU work; it cannot hide a
one-second read service with only that lead. A fast GPU kernel immediately
before the gap cannot fix the prerequisite row I/O. The observed CPU peak is
90.75 C, GPU76 C; minimum sampled available memory is70,663,416 KiB. These
samples do not characterize page-cache residency or prove absence of reclaim.

## The storage representation is different from numerical quantization

The selected PLE tensor is **BF16**, not an IQ2/Q2 expert matrix. Its shape is
`160 x 320001536`, 320 encoded bytes per row and102,400,491,520 bytes total.
A2K chunk requests32,768 rows and produces20 MiB of F32 staging output.
The on-disk BF16 values have not been narrowed or changed in this analysis.

A new read-only metadata check binds the unchanged model stat and boot,
parses about4.05 MB of GGUF header metadata, and reads **no tensor payload**.
The live filesystem is Btrfs with `compress=zstd:1`. Five bounded64KiB FIEMAP
queries, flags0/no-sync, each return encoded regions of131,072 logical bytes
inside the PLE table. The extents agree with the retained October2 samples.
This establishes the sampled regions' encoding, not a whole-file survey or
that every access physically reads128KiB.

Btrfs stores compressed data in bounded extents; random accesses can require
work on a region larger than one320-byte row. The mount option by itself would
not establish an existing file's encoding. The FIEMAP witnesses provide the
additional evidence here. No file rewrite, defragmentation, mount change or
cache eviction was performed. [Btrfs compression documentation](https://btrfs.readthedocs.io/en/latest/Compression.html).

The legacy raw field `input_operations` is `ru_inblock`, retained unchanged for
frozen-review reproducibility. The derived report instead exposes
`ru_inblock_raw` and a separately named512-byte **accounting equivalent**.
Linux task accounting derives this counter from accounted read bytes; it is
not a count of `pread` calls or a block-device trace. At A8K its equivalent is
364.43 times returned bytes; B2K is153.52 times. Neither number proves SSD
traffic or bandwidth. The live kernel is7.2.2-1-cachyos with task-I/O accounting
enabled; reviewed upstreamv6.17 source documents the interpretation but is not
a bit-identical audit of that kernel. Historical reports' `physical_read_bytes`
field comes from process accounting and has the same physical-traffic limit.
[Linux task-I/O accounting](https://raw.githubusercontent.com/torvalds/linux/v6.17/include/linux/task_io_accounting_ops.h).

## Exact row-address census through128K

The original physical input and freshly verified GGUF hash parameters are
passed to the actual C17 `lie_qwen_ngram_plan`. An independent integer Python
implementation compares **every planned ID** at all64 depths2K..128K. All
vectors and history tails match. In the first16 depths, each process's actual
unique-row decoder call count also matches exactly:32/32 checks. This is
CPU index planning, not model forward or a new128K performance run.

| Context | Distinct rows in current2K | Seen in earlier prompt chunks | 128KiB address bins | Bytes to retain all earlier/current unique rows |
|---|---:|---:|---:|---:|
| 2K | 32,055 | 0 | 31,473 | 10,257,600 |
| 8K | 31,999 | 1,487 | 31,458 | 39,886,720 |
| 16K | 31,840 | 2,326 | 31,235 | 78,159,360 |
| 32K | 32,056 | 3,705 | 31,451 | 152,094,080 |
| 64K | 31,925 | 5,195 | 31,356 | 293,342,080 |
| 128K | 32,032 | 5,988 | 31,458 | 561,748,160 |

[All64 census points](PLE-ROW-ADDRESS-CENSUS-128K.csv). Address bins are
geometric buckets, not a full extent map or device-I/O measurement. Rows can
straddle a bucket/page boundary. At8K only607 bins contain multiple rows;
the maximum occupancy is3. Broadly reading128KiB for every request would
transfer far more user-space data, with little intra-chunk reuse. That census
does not rule out a carefully measured page-grouped algorithm on other inputs.

Prior-chunk overlap is an opportunity bound, not an attainable cache hit rate.
At128K,26,044 of32,032 distinct rows are new within the known prompt. Even a
cache retaining every earlier prompt row would still need those first reads.
The encoded-only561.7 MB excludes keys, metadata and staging outputs; it is not
an admitted allocation or a reason to bypass the reader's existing memory cap.

There are three separate caches: encoded PLE rows; the filesystem page cache;
and model KV/prefix state. The8MiB PLE budget rounds down to16,384 slots and
5MiB of encoded rows, less than one chunk's roughly10MiB. Large jobs deduplicate
and sort IDs but perform cache lookup in the workers; new rows can evict old
entries while the sorted gather progresses. R209 observes only0.292–0.429%
cache hits after the first point. The study does not simulate exact32-worker
replacement order or count the geometric reuse as measured hits.

## Historical fixes and alternative explanations

`POSIX_FADV_RANDOM` was already tested on the older aligned DIRECT C++ reader:
retained summary1546.242 ms NORMAL versus1561.589 ms RANDOM, four distinct
order-balanced first-position sets per arm. Source/patch/checker and summary
remain available; the original raw log directory is absent in this checkout,
so this is not a newly completed full raw re-audit. Current C17 buffered I/O,
corpus inputs and process geometry differ. The result is neither a current
matched rejection nor a permanent algorithm veto, but it supplies no basis
for promoting RANDOM now. The advice changes the open file's read policy,
not the stored compressed extents.
[Historical scope](../../../../../Q2-PLE-CACHE.md),
[Linux advice implementation](https://raw.githubusercontent.com/torvalds/linux/v6.17/mm/fadvise.c).

Git source history shows C17's optional RANDOM block and explicit default0
introduced together in0ddfbcd8f. No evidence was found that this path removed
an enabled successful RANDOM fix. R134–R136 later qualify buffered BF16/160
on gfx1151; the generic/explicit I/O fallbacks stay separate. R74's64K-row
retention comparison has mixed whole-model results and stays default OFF.
Neither negative is erased by the new diagnosis.

A source search also distinguishes unrelated page-release calls.
`lie_weight_file_release_pages` advises a whole safetensors file in CUDA
loaders; that is not the selected Qwen GGUF HIP call chain. The HIP uploader's
fallback advises only its uploaded task range. No whole-PLE eviction is
established by the mere presence of `DONTNEED` elsewhere. Actual residency
history, device requests and asynchronous decompression work remain unobserved.
There is no demonstrated fix regression to revert from this evidence.

## Ranked disposition and remaining checks

| Mechanism | Current evidence | Disposition |
|---|---|---|
| Decoder/vectorization or smaller H2D alone | Decoder union a few ms; R208 copies about1ms; stalls reach seconds | Does not explain the dominant wait; preserve numerical values |
| Enable RANDOM alone | Historical no-benefit report; current selected I/O differs | No promotion or blind repeat; distinct current test only if separately justified |
| Coalesce every128KiB region | Roughly one useful row per geometric bucket | Do not assume locality or bandwidth gain |
| Grow encoded-row cache alone | Actual hits ~0.3%; most rows are first-in-prompt; R74 mixed | Partial reuse target, not a cold-read cure; retain resource accounting |
| Preserve existing cache hits before sorted misses evict them | Actual worker cache lookup and capacity mismatch identified | Concrete C17 hypothesis; needs bounded same-budget CPU oracle and current-path comparison |
| Bound I/O issue width / preparation lead |32 readers spend much time inside reads; current lead~30ms | Measure one factor at a time; less contention or earlier work is not a proven gain |
| Separate filesystem storage service from scheduling/decompression | Counters and sampled encoded extents support this distinction, not a full cause | Remaining causal discriminator before a representation/layout intervention |

The next implementation should retain byte-exact BF16 rows and normal decode,
start with one bounded current-reader mechanism, and pass cancellation,
duplicate/tail/error/budget/lifetime fixtures before model timing. Price any
retention layout or temporary artifact explicitly; this diagnostic authorizes
no checkpoint rewrite or filesystem tuning. A comparison must keep current
PP2048/chunk2048/TG128 corpus-walk, exact inputs, process/cache policy, slow
samples and separate PP/AR checks through128K. Profiles and synthetic gathers
cannot substitute for that acceptance run.

This closes the reader-attribution subtask, not R02/P05 or the16 remaining
proposal families. GPU HC target savings of1.773–3.471ms through128K stay
retained; they do not explain a1–2second PLE service delay. GPU work remains
necessary for the remaining warm-path compute deficit and the overall targets.

The subsequent [deeper offline audit](READINESS-DEEP-AUDIT.md) recomputes actual
read concurrency and the same64 C17 row vectors. It finds a full32-call pool
during92.559%of summed service, and a serial sorted-cache bias toward later
heads. Its cache-first address benefit is limited; it remains separate from
the running R210 model comparison and makes no new performance claim.

## Closure and retained evidence

Plan `83de478e099479f631ab48757ae3ae7693b21d0b75f113f3cef7d358e05ea318`;
strong `684121cdd47f6c0cb267cd8e59a8a44a72d8818a1593c89c0f80b94057b71934`;
release `d83c2d2454a4f28ed44431f1021d521a7ed4ad20c79dc921a4e96ab18262f412`.
All42 collected hashes, the frozen reviewer, independent CPU replay and two
external owned-process/KFD/modelstat/registry scans pass. The standing original
five-FD waiver applies; no held/released-FD claim is made. No GPU job, waiter,
reservation or future grant remains. Metadata/census/report generation are
separate CPU-only follow-ups and do not modify the frozen review or receipts.

Portable [validation and all metrics](../../../../../development/validation/qwen-row-service-2026-10-21.json);
local raw records, source audits, report reproduction and retained exits:
`evidence/q2-ar-prefill-recovery-20261019/r209-row-service/`.
