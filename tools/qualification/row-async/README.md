<!-- SPDX-License-Identifier: MIT -->
# Private asynchronous row batches

R286 prepares a bounded delivery candidate for the existing R02 item. The
normal product has `LIE_ROW_ASYNC_BATCH_DIAGNOSTIC=0`. Private clients must
compile that macro, link `src/row_async_batch.c`, and explicitly latch
`LIE_DIAG_ROW_ASYNC_BATCH=1` before reader creation. This is not a public tuning
option or admitted product policy.

Each existing reader retains its eight-row dispatch group. For buffered BF16
rows with160 elements, groups larger than one submit their cache misses together
through a private io_uring. The existing cache publication and BF16-to-F32
conversion run after completion; duplicates, output indices, tags, priorities
and tickets retain their contracts. Single-row dispatch, direct I/O, other
shapes and the OFF control keep the ordinary reader. No future prompt is read.

One ring holds at most eight logical operations. Partial reads and EINTR retry
only the unfinished row. CQEs are associated by slot, never arrival order.
Infrastructure failure poisons the ring and synchronously cancels its issued
operations. If cancellation fails, checked close retains the ring, encoded
buffers and backing descriptor until a successful retry. Kernel writes never
target caller-owned float output. Cancellation of a model ticket still retires
already issued work before releasing that output borrow.

The32 userspace readers are preserved. Each ring requests at most one bounded
io-wq fallback worker; this can add kernel workers and is not a claim that total
thread count is unchanged. Actual32-ring private qualification accounts for
349184 additional bytes of objects, encoded buffers and mapped rings. Kernel
metadata and thread stacks are excluded and must be charged separately when
assessing the model. Setup fails visibly if the API or resource limit is unavailable;
it does not silently label synchronous execution as an asynchronous measurement.

Build the CPU fixtures without a model or GPU:

```sh
cmake -S tools/qualification/row-async -B build/row-async -G Ninja
cmake --build build/row-async --parallel 2
ctest --test-dir build/row-async --output-on-failure
```

Use `-DLIE_ROW_ASYNC_SANITIZERS=ON` for ASan/UBSan/LSan. The22 cases include a
simulated syscall ABI with reversed completions, partial submissions, short
reads, EINTR, EOF, descriptor/setup/worker-limit faults, poisoned rings and
failed-close retry; real-kernel tests exercise reads, cancellation and the
shared reader. A sandbox syscall refusal is a failed/unverified kernel test,
not a successful skip.

The separately frozen `.157` CPU scope passes four real-kernel cases on new
private983053-byte files, each with8 verified compressed extents and0/241
resident pages before reading. The reader case selects32 rings. The initial
compressed-file fixture failure remains retained; the corrected fixture uses
row-specific sentinels and compressible interiors, and keeps its own file linked
until retirement. These are correctness/resource checks, not model throughput.

Six complete disabled reader objects match their parent byte-for-byte. The
normal benchmark, numerical kernels and public row-reader ABI remain unchanged.
Private bench/server linkage is verified against the retained normal products;
the same cold create/close probe runs in both comparison roles. R287 now verifies
actual model selection and completes the [matched PP/AR curve through 128K](../../../docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-ASYNC-MODEL128K.md):
aggregate PP +6.752%, AR -0.025367%, with four regressing PP depths and large
process-history variation. R293 also completes the
[full 256K envelope](../../../docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-ASYNC-MODEL256K.md):
512 measured points, 256 separately declared warmup points, 103 verified hashes
and exact CPU replay pass. Aggregate PP improves 7.138% with both adjacent
pairs positive; 124 of 128 depths improve. All four negative PP depths and the
first candidate's 2K/4K AR losses remain retained. The sampled model process
peaks at 52 threads in every arm and reports no io-wq worker tasks; sampling
does not establish a complete lifetime census. Normal admission, history/AR
interference and complete kernel-worker accounting remain open.
See the [qualification record](../../../docs/development/validation/qwen-row-async-batch-2026-10-24.json)
for source/plan/binary hashes, actual failures and all results.

The code is first-party MIT C17 over Linux UAPI headers. The implementation
uses the documented [submission/completion contract](https://man7.org/linux/man-pages/man2/io_uring_enter.2.html)
and [synchronous cancellation contract](https://raw.githubusercontent.com/axboe/liburing/master/man/io_uring_register_sync_cancel.3),
without a liburing dependency or copied kernel implementation. Upstream
[Btrfs7.2 advertises buffered asynchronous reads](https://raw.githubusercontent.com/torvalds/linux/v7.2/fs/btrfs/file.c);
that capability alone does not establish a performance benefit.
