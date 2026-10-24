/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_ROW_BACKING_H
#define LIE_QWEN_ROW_BACKING_H
#include "lie/row_backing.h"
#include "lie/row_reader.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Shared cold-load policy for the Qwen table owner.
 * Applies only to the measured gfx1151 BF16/160 table and compressed source
 * extents. The returned FD owns byte-identical encoded weights at offset zero.
 * UNAVAILABLE/BUSY/LIMIT/DEADLINE permit the original file path. Other failures
 * must be reported. An unsupported route has no filesystem side effects.
 * This is independent of request/KV caches and performs no GPU work. */
lie_backing_status lie_qwen_row_backing_open(const lie_row_reader_options *,
    const char *architecture, lie_backing_result *);
typedef struct {
    lie_backing_status backing_status, close_status;
    lie_row_status reader_status;
    bool selected, reused;
    uint64_t bytes, copy_ns, verify_ns;
    size_t scratch_bytes;
} lie_qwen_row_storage_info;
/* Open the existing reader with the admitted storage, then retire the temporary
 * descriptor. No per-request hook, numerical conversion or cache-policy change.
 * On a partial reader failure, *reader remains owned by the caller for checked
 * lie_row_reader_close, as with the underlying constructor. A backing close
 * failure is reported even if the reader was created successfully. */
lie_row_status lie_qwen_row_storage_create(const lie_row_reader_options *,
    const char *architecture, lie_row_reader **reader, lie_qwen_row_storage_info *);
#ifdef __cplusplus
}
#endif
#endif
