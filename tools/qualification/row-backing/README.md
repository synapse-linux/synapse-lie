<!-- SPDX-License-Identifier: MIT -->
# Private exact row-backing qualification

This C17 cold-boundary candidate substitutes one already-qualified read-only
descriptor for the BF16/160 PLE table. The original reader, row ordering,
encoded bytes, cache budget, worker count and numerical conversion remain the
same. There is no per-read hook and no automatic export or model modification.
It is not compiled into either normal product and has not run on original weights.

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

The hypothesis addresses compressed random-read servicing, conditional on the
R301 wakeup evidence. It does not establish compression as the sole cause of
the historical decline. An independently reviewed original-model comparison
with PP2048/TG128 and complete depth/AR guards is still required.
