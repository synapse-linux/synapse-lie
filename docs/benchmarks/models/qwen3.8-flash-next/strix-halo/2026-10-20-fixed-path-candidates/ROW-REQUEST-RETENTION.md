<!-- SPDX-License-Identifier: MIT -->
# Per-request encoded-row retention: CPU-qualified delivery primitive

R272 implements the first small block required by the mixed
[R270 phase/context result](ROW-PHASE-ADMISSION-MODEL256K.md). The old private
cold policy cannot change after any submission. A context selector must not
work around that lifetime contract by changing a reader-wide policy while
other reads are issued.

The new private C17 entry points copy one encoded-row publication limit into
the accepted request. Zero preserves native publication. A positive limit
suppresses publication of missed rows at/above that limit, while every row
still permits a cache hit and every miss is read and decoded normally. No
stored bits, mathematical kernel, file/read ordering or output ordering change.
There is no new live global setter, worker, lock or cache payload allocation.

The staging entry uses the same immutable model/sequence/generation/revision/
frontier key, copied row IDs, reserved storage and output-borrow retirement.
Its limit is handed to the reader before dispatch. Another request, cancellation
or ticket-slot reuse cannot rewrite issued work. An invalid limit preserves
the destination ticket/output and staging reservation. Stage release detaches
the consumer even when issued I/O still owns the independent stage buffers.

`LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC=1` is qualification-only. Normal builds
omit its fields, entry points and counters; reader/stage ABI2 is unchanged.
The former private cold-admission and this per-request variant cannot be
compiled together, avoiding two competing publication policies. The generic
reader does not infer prefill/decode from row count. The eventual shared C17
model owner must supply real layout, phase, context and supported-cohort policy.

## Actual checks

- Ten new private-file C17 cases cover native/bounded limits, invalid bounds,
  simultaneous requests with different policies, cache hits above the bound,
  cancellation, stale keys, caller ID/key mutation, deferred staging copies,
  freeing detached outputs while I/O retires, EINTR/short reads and real EIO.
- All42focused CTests pass normally and with ASan/UBSan/LeakSanitizer. No
  sanitizer suppression is used; leak detection is explicitly enabled outside
  ptrace. These are byte-preparation/lifetime fixtures, not model inference.
- All six complete-object comparisons are byte-identical: before/after
  `row_reader.c` and `row_stage.c` with the normal flag0, retained private cold
  admission, and retained private service-credit configuration. This includes
  instructions and relocation/symbol data. A C++20 private-header check passes.
- The first CMake configuration failure1 is retained. A later CTest exit8
  contains two incorrect fixture expectations: a different generation is
  `LIE_ROW_STALE`, as in the unchanged public contract. Correcting the test
  alone makes both pass; no production error is hidden or relabeled.

All commands are local, GPU-masked, nice10, at most two build jobs, with a98C
guard. Successful normal/sanitizer/object checks peak68.0/80.125/68.5C.
No GPU job, original-model payload read, remote build, performance comparison,
normal default, MTP change or future GPU admission occurs in this block.

## Remaining shared model connection

This closes only request-level retention delivery. It does not yet implement
the context selector or claim that a model reaches these entry points.

1. Bind actual immutable n-gram vocabularies/offsets; never infer the cut by
   dividing total rows in half. Unknown layouts/resources preserve native work.
2. Select from authoritative phase/frontier and configured/actual cohort state
   in the shared C17 preparation owner. Preserve AR/MTP/vision/unsupported
   fallbacks and test cancellation, restore, lookahead and context boundaries.
3. Verify actual bench/server bindings and unchanged numerical modules.
4. Freeze a fresh prospective comparison and qualify whole-history PP/AR
   through256K before any normal admission. R270's descriptive favorable band
   is a hypothesis, not an automatically qualified winner-only table.

[Qualified source,commands,failures,object hashes and thermal evidence](../../../../../development/validation/qwen-row-request-retention-cpu-2026-10-23.json).
