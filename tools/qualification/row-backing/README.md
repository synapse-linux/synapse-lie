<!-- SPDX-License-Identifier: MIT -->
# Private exact row-backing qualification

## Current direct-original route (R314/R315)

The qualified `.157` original now has uncompressed ngram extents and the normal
shared C17 constructor reads it directly, without a duplicate payload. R314
qualifies the standalone `inplace-storage.py` preparation under its frozen,
owner-authorized keeper: a private range-only fixture, then exact original
range `[44806635520,147207127040)`, with complete GGUF SHA256 before/after.
The preparation tool performs no GPU work or numerical conversion; its bounded
keeper owns admission, deadline, thermal monitoring and child retirement. It is
never called by normal model loading. R315 verifies all128 original-model
frontiers through256K, the direct cold binding, native vectors and images,
37hashes, exact CPU replay and external closure. Both redundant LIE copies are
retired afterwards; all small receipts and historical binaries remain.
[Complete current result](../../../docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/DIRECT-ORIGINAL-ROW-STORAGE-MODEL256K.md).

The following sections retain the earlier experiment/prototype history. Their
provisional status statements apply at the named historical checkpoint.

## Historical private descriptor experiment (R304/R305)

This C17 cold-boundary candidate substitutes one already-qualified read-only
descriptor for the BF16/160 PLE table. The original reader, row ordering,
encoded bytes, cache budget, worker count and numerical conversion remain the
same. There is no per-read hook and no automatic export or model modification.
It is not compiled into either normal product. R304 completed two original-model
warmups with identical native output vectors through32K, but its frozen checker
failed before the measured ABBA. R305 completes all96frontiers with the corrected
checker,103 hashes and identical independent replay. PP1494.596 to1495.291t/s
is+0.046%; both paths stay fast, so the major historical delay is not reproduced
and no remedy/default admission follows. Full256K history remains unqualified.

The surrounding frozen qualification must first compare the complete source
range and backing bytes, bind immutable metadata, and verify the backing's
actual filesystem extent representation. A matching filename or file size is
insufficient. The source GGUF and filesystem-wide settings remain unchanged.
Creation time, storage cost and preparation/cache-history effects must be
reported separately from subsequent inference. No future input is prewarmed.

`LIE_DIAG_ROW_BACKING=1` enables this private probe. The runner passes its own
read-only descriptor in `LIE_DIAG_ROW_BACKING_FD` and an exact canonical decimal
identity tuple in `LIE_DIAG_ROW_BACKING_ID`: seven source stat fields, seven
backing stat fields, source offset, row count and element count. Each stat tuple
is device, inode, bytes, mtime seconds/nanoseconds and ctime seconds/nanoseconds.
Malformed, changed, writable, aliased or incompatible inputs fail before reader
creation. The inherited FD remains caller-owned; the reader owns its reopened FD.

The cold `LIE_ROW_BACKING_CREATE` record reports **requested** reader options:
8MiB cache and readers=0 for automatic pool sizing. The existing reader normalizes
the BF16/160 cache to16,384 power-of-two slots (5MiB payload), with up to32readers.
These are distinct contracts. The runtime's5,703,936owned bytes include its cache
metadata and scratch; they are checked independently at every model frontier.

The hypothesis addresses compressed random-read servicing, conditional on the
R301 wakeup evidence. It does not establish compression as the sole cause of
the historical decline. An independently reviewed original-model comparison
with PP2048/TG128 and complete depth/AR guards is still required.

## Cold cache ownership prototype (R308, CPU only)

`src/row_backing.c` and `include/lie/row_backing.h` prepare and reuse an exact file range through a borrowed
private-directory FD. They are not linked into the normal products or the
running R306 binary. No new GPU result follows from their CPU qualification.
The intended caller is the shared model-table owner used by bench and server;
source selection, directory admission and normal-product integration stay open.

The first creation preserves encoded bytes and compares the entire copy with
the source. It verifies complete unencoded extent coverage, seals the files,
and atomically publishes data and receipt in one directory rename. Source
inode/size/timestamps and range identify the entry; the receipt binds the sealed
backing inode too. Reuse reads only the 256-byte receipt and file metadata.
No data are published after a copy, close, identity or deadline failure.
Incomplete or changed entries are rejected, not overwritten. A competing
builder returns immediately; small lock inodes remain to prevent lock races.

The caller supplies disk allowance, free-space floor and an absolute deadline.
Preparation uses about 2 MiB of bounded scratch; disk and initialization costs
are separate from subsequent inference. Deadlines are checked between chunks;
an outer keeper must bound a stalled filesystem syscall. Only newly created
owned files receive compression flags and cache advice. Source files, host-wide
cache policy, row ordering, numerical decoding and GPU modules are unchanged.

Twenty-five cases pass normally and under ASan/UBSan/LeakSanitizer, including
partial I/O, EINTR, corruption, stale source, symlinks, concurrent ownership,
budget/deadline refusal and checked close errors. The initial sandbox LSan
failure is retained; the complete unsandboxed CPU replay passes.
[Exact CPU record](../../../docs/development/validation/qwen-row-backing-cache-cpu-2026-10-24.json).

The C17 files above were moved without changing their copy/reuse/retirement
logic. `src/models/qwen_row_backing.c` adds the cold model admission boundary
under qualification, still unselected by the normal products. It checks the
measured gfx1151 BF16/160 table and actual compressed extents before accessing
a private LIE directory under the user's cache base. The storage allowance is
one exact table, with an 8GiB free-space floor and a 900-second preparation
deadline. Existing numerical and request/KV cache policies are independent.
The directory and backing FDs have checked retirement. Unsupported targets and
unencoded sources do not create cache entries. No old entries are deleted.
The automatic-boundary fixture uses sparse synthetic metadata and a stubbed
cache backend; it proves selection and ownership, not original-model performance.


R306 now completes the full256K ABBA: PP852.515 to1274.660t/s (+49.518%),
all128 depth averages improve, both pairs improve at118. AR26.539 to26.569,
identical native IDs and GPU module. This is the private binding measurement;
[all samples and limits](../../../docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/EXACT-ROW-BACKING-MODEL256K.md).
R310 connects the normal NgramTable through C17 `lie_qwen_row_storage_create`,
which admits automatic storage, creates the original reader and retires the
temporary FD with checked errors. Shared bench/server links and64normal plus
64sanitized ownership cases pass. Normal first creation/reuse model qualification
remains separate; the earlier private probe is not linked into normal products.

For the [December Q4 rechecks](../../../docs/PROGRESS.md#december-18--q4-ar-with-existing-lossless-row-backing),
compile `reuse-only.c` and link it into the diagnostic bench with
`-Wl,--wrap=lie_backing_open`. The wrapper preserves the storage options
and clears `allow_create`. Use the same binary for both arms. Clear
`HOME` and `XDG_CACHE_HOME` for the GGUF control, and supply the cache
root via `XDG_CACHE_HOME` for the arm with a verified sealed table.
The independent review requires the logged row source and zero copy
and scratch on both arms. Normal binaries use the ordinary link.
