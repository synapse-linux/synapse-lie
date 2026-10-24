/* SPDX-License-Identifier: MIT */
#ifndef LIE_ROW_ASYNC_DIAGNOSTIC_H
#define LIE_ROW_ASYNC_DIAGNOSTIC_H
#include "lie/row_reader.h"
/* Private link-only qualification, available only with
 * LIE_ROW_ASYNC_BATCH_DIAGNOSTIC=1. Normal products do not expose this API. */
typedef struct {
    uint32_t rings, width, bounded_workers_per_ring;
    size_t owned_bytes;
    uint64_t batches, rows, failures;
} lie_row_async_diagnostic;
lie_row_status lie_row_reader_async_describe(lie_row_reader *, lie_row_async_diagnostic *);
#endif
