/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_ROW_BACKING_H
#define LIE_QWEN_ROW_BACKING_H
#include "lie/row_backing.h"
#include "lie/row_reader.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Cold-load policy under qualification; not yet selected by either product.
 * Applies only to the measured gfx1151 BF16/160 table and compressed source
 * extents. The returned FD owns byte-identical encoded weights at offset zero.
 * UNAVAILABLE/BUSY/LIMIT/DEADLINE permit the original file path. Other failures
 * must be reported. An unsupported route has no filesystem side effects.
 * This is independent of request/KV caches and performs no GPU work. */
lie_backing_status lie_qwen_row_backing_open(const lie_row_reader_options *,
    const char *architecture, lie_backing_result *);
#ifdef __cplusplus
}
#endif
#endif
