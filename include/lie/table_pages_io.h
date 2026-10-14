/* SPDX-License-Identifier: MIT */
#ifndef LIE_TABLE_PAGES_IO_H
#define LIE_TABLE_PAGES_IO_H
#include "lie/table_pages.h"
#include "lie/io_pool.h"
#include "lie/io.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_table_pages_io lie_table_pages_io;
typedef struct {uint64_t metadata_bytes,scratch_bytes,worker_stack_bytes,total_bytes;} lie_table_pages_io_sizes;
typedef struct {
    uint32_t started,pending,retiring,done;
    uint64_t live_scratch_bytes;
    lie_status status;lie_error error;
} lie_table_pages_io_state;
/* Generic C startup owner: one borrowed queue dispatches a temporary reader
 * pool. Shape/heap/stack admission precedes allocation or payload reads. */
lie_status lie_table_pages_io_plan(const lie_table_page_sizes *,lie_table_pages_io_sizes *,lie_error *);
/* Creator-only lifecycle. Copies no table data. Queue and its shared notice,
 * immutable ranges/mappings/FDs outlive checked close. No worker starts until
 * start; scratch allocation and queue admission are exclusive to that start. */
lie_status lie_table_pages_io_create(const lie_table_page_range *,uint32_t,uint32_t readers,lie_io *,uint64_t budget,lie_table_pages_io **,lie_error *);
lie_status lie_table_pages_io_start(lie_table_pages_io *,lie_error *);
/* Nonblocking named-ticket consumption and temporary worker retirement. Read
 * failure is reported by snapshot only after every invoked read and pool
 * worker retires. Never cancels started reads. The reactor drains the borrowed
 * wake before step; pending retirement waits on that same notice. */
lie_status lie_table_pages_io_step(lie_table_pages_io *,lie_error *);
lie_status lie_table_pages_io_snapshot(lie_table_pages_io *,lie_table_pages_io_state *,lie_error *);
/* Pending work refuses with INVALID, retaining its queue/range loans. The
 * caller continues step on real notifications, including on loading failure.
 * No thread join of unpublished work or abandonment of blocking I/O. */
lie_status lie_table_pages_io_close(lie_table_pages_io **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
