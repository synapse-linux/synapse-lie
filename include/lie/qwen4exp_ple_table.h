/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN4EXP_PLE_TABLE_H
#define LIE_QWEN4EXP_PLE_TABLE_H
#include "lie/gguf_source.h"
#include "lie/qwen4exp_gguf.h"
#include "lie/io.h"
#include "lie/row_read.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_QWEN4EXP_PLE_TABLE_ABI 1u
typedef struct lie_qwen4exp_ple_table lie_qwen4exp_ple_table;
typedef struct {
    uint32_t abi_version,struct_bytes,max_rows;
    uint64_t metadata_budget_bytes;
} lie_qwen4exp_ple_table_options;
typedef struct {
    uint32_t max_rows,hidden;
    size_t output_bytes,scratch_bytes;
    uint64_t metadata_bytes,table_file_bytes;
} lie_qwen4exp_ple_table_sizes;

/* The Q2 profile's BF16 PLE tensor is one 320,001,536-row GGUF table. This
 * owner keeps it SSD-addressed and borrows only the file descriptor/source;
 * it never maps or preloads the payload. Plan admits per-lookup caller buffers
 * and metadata before the random descriptor is opened. */
lie_status lie_qwen4exp_ple_table_plan(const lie_qwen4exp_gguf *,
    const lie_qwen4exp_ple_table_options *,lie_qwen4exp_ple_table_sizes *,lie_error *);
/* The bound GGUF/model outlive this owner. A nonnull partial owner may be
 * returned on failure and must be retired with close. */
lie_status lie_qwen4exp_ple_table_create(const lie_qwen4exp_gguf *,
    const lie_qwen4exp_ple_table_options *,lie_qwen4exp_ple_table **,lie_error *);
/* count is the number of selected n-gram head rows, not input tokens. IDs are
 * the shared planner's physical U32 table rows. Unique adjacent BF16 rows are
 * read in bounded runs and restored to caller order. `io`, when present, is
 * the existing bounded SSD read batch; this call creates no worker. Output
 * and scratch are caller-owned until all dispatch participants retire. */
lie_status lie_qwen4exp_ple_table_gather_layout(const lie_qwen4exp_ple_table *,
    uint32_t count,size_t *output_bytes,size_t *scratch_bytes,lie_error *);
lie_status lie_qwen4exp_ple_table_gather(lie_qwen4exp_ple_table *,
    const uint32_t *row_ids,uint32_t count,void *output,size_t output_bytes,
    void *scratch,size_t scratch_bytes,const lie_io_batch *io,
    lie_row_read_stats *,lie_error *);
/* Nonblocking admission of the same SSD gather on an existing bounded LIE I/O
 * queue. The request descriptor is copied, while its table, row IDs, output,
 * scratch, optional row-read batch and stats remain borrowed until the ticket
 * is released. The callback uses its existing I/O task batch by default for
 * bounded parallel row reads; an explicit shared batch can override it. The
 * caller polls/takes the ticket on its reactive owner, then queues H2D from
 * the pinned output into the shared CUDA stream. No worker or queue is created
 * here. */
typedef struct {
    lie_qwen4exp_ple_table *table;
    const uint32_t *row_ids;
    uint32_t count;
    void *output;
    size_t output_bytes;
    void *scratch;
    size_t scratch_bytes;
    const lie_io_batch *row_read_io;
    lie_row_read_stats *stats;
} lie_qwen4exp_ple_table_gather_request;
typedef struct {
    lie_qwen4exp_ple_table *table;
    lie_io_ticket io;
} lie_qwen4exp_ple_table_ticket;
lie_status lie_qwen4exp_ple_table_gather_submit(lie_io *,
    const lie_qwen4exp_ple_table_gather_request *,
    lie_qwen4exp_ple_table_ticket *,lie_error *);
/* As above, with explicit queue-capacity backpressure. `would_block` is always
 * initialized to zero and set only when queue admission returned WOULD_BLOCK;
 * resource, ownership and table errors remain terminal. */
lie_status lie_qwen4exp_ple_table_gather_try_submit(lie_io *,
    const lie_qwen4exp_ple_table_gather_request *,
    lie_qwen4exp_ple_table_ticket *,uint32_t *would_block,lie_error *);
/* Call after take_ticket and after any H2D transfer has retired. This releases
 * both the LIE I/O result slot and the asynchronous table-owner loan. */
lie_status lie_qwen4exp_ple_table_gather_release(lie_io *,
    lie_qwen4exp_ple_table_ticket,lie_error *);
/* Creator-only checked close; active gather participants retain the owner. */
lie_status lie_qwen4exp_ple_table_close(lie_qwen4exp_ple_table **,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
