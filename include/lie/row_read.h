/* SPDX-License-Identifier: MIT */
#ifndef LIE_ROW_READ_H
#define LIE_ROW_READ_H
#include "lie/row_gather.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_ROW_READ_MAX_BYTES (1024u*1024u)
#define LIE_ROW_READ_WORKERS 64u
#define LIE_ROW_READ_FALLBACK_WORKERS 16u
typedef struct {uint32_t group,rows;uint64_t offsets[3];} lie_row_read_source;
typedef struct {
    size_t output_bytes,scratch_bytes,plane_offsets[3];uint32_t jobs_capacity;
} lie_row_read_sizes;
typedef struct {uint64_t rows,unique_rows,read_calls,source_bytes,staged_bytes;} lie_row_read_stats;
typedef lie_status (*lie_row_read_fn)(void *,uint32_t group,uint64_t offset,void *,size_t,lie_error *);
/* TensorFold SSDTable byte flow: sorted unique global rows (matrix order),
 * component-major adjacent runs <=1 MiB, up to 64 participants (caller and
 * helpers) claim run indices dynamically, then inverse gather in original
 * selection order. A zero plane width omits that component; at least one
 * plane must remain active. This also supports single-plane BF16 table rows.
 * No conversion,
 * mapping, worker creation, cache, allocation or device access. File ownership
 * and identity are the reader's contract. Caller scratch/output stay exclusive
 * until every dispatched batch retires, including after a read failure. */
lie_status lie_row_read_plan(uint32_t sources,uint32_t groups,const size_t widths[3],uint32_t count,lie_row_read_sizes *,lie_error *);
lie_status lie_row_read(const lie_row_read_source *,uint32_t sources,uint32_t groups,const size_t widths[3],
    const lie_row_ref *,uint32_t count,void *out,size_t bytes,void *scratch,size_t scratch_bytes,
    lie_row_read_fn,void *context,lie_row_read_stats *,const lie_io_batch *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
