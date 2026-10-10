/* SPDX-License-Identifier: MIT */
#ifndef LIE_ROW_TABLES_H
#define LIE_ROW_TABLES_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_ROW_TABLES_ABI 1u
typedef struct { void *data; uint64_t bytes; } lie_row_tables_span;
/* Opaque backend address and borrowed used extent, never read by this core.
 * A null/zero loan is allowed for an unused field. Backend-specific consumers
 * validate required fields, element types, capacities and device identity. */
typedef struct { uint64_t address, bytes; } lie_row_pointer_loan;
typedef struct {
    uint32_t first, rows;
    lie_row_tables_span pointers;  /* HOST loan[layers,pointer_fields]. */
    lie_row_tables_span auxiliary; /* HOST I64[auxiliary_fields], or empty. */
} lie_row_tables_segment;
typedef struct {
    uint32_t abi_version, struct_bytes, streams, layers, pointer_fields;
    uint32_t auxiliary_fields, pointer_alignment;
    lie_row_tables_span segments; /* Immutable HOST segment[streams]. */
} lie_row_tables_args;
typedef struct {
    uint32_t rows, streams, layers, pointer_fields, auxiliary_fields;
    uint32_t max_rows, max_end, pointer_alignment;
    uint64_t i32_bytes, i64_bytes, auxiliary_bytes;
    /* Element offsets: POSR, SID, FIRST, COUNTS. Pointer tables are I64
     * [layer,field,stream]; auxiliary tables I64[field,stream]. */
    uint64_t positions, stream_ids, first, counts;
} lie_row_tables_info;
/* Shared C17 contiguous-row/cache-table packing. The model/backend adapter
 * selects field names and supplies current loans, including after cache moves.
 * Positive rows and first+rows fit signed I32. Addresses fit signed I64 and
 * caller-selected power-of-two alignment (1..4096); extents cannot wrap.
 * No allocation, CUDA call, HTTP, thread, device read, numerical forward,
 * commit or wait. Inputs are real HOST descriptors, not device pointers.
 * All used output prefixes/info are disjoint from one another, input metadata
 * and every pointed loan. Refusals preserve outputs/info; suffixes untouched.
 * Error storage is independent caller-owned memory. Caller serializes inputs
 * and retains tables/cache loans through actual consumer completion, including
 * partial enqueue failure/cancellation. Packing never authorizes publication. */
lie_status lie_row_tables_layout(const lie_row_tables_args *,lie_row_tables_info *,lie_error *);
lie_status lie_row_tables_pack(const lie_row_tables_args *,lie_row_tables_span,
                              lie_row_tables_span,lie_row_tables_span,
                              lie_row_tables_info *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
