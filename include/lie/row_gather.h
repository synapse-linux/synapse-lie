/* SPDX-License-Identifier: MIT */
#ifndef LIE_ROW_GATHER_H
#define LIE_ROW_GATHER_H
#include "lie/io_batch.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { uint32_t matrix,row; } lie_row_ref;
typedef struct {
    uint32_t group,rows;
    const void *planes[3];size_t plane_bytes[3];
} lie_row_source;
typedef struct {
    size_t output_bytes,scratch_bytes,plane_offsets[3];uint32_t jobs_capacity;
} lie_row_gather_sizes;
typedef struct { uint64_t rows,jobs,source_bytes,staged_bytes; } lie_row_gather_stats;
typedef struct { uint32_t group,first,count; } lie_row_gather_piece;
typedef struct {
    const uint32_t *positions;const lie_row_gather_piece *pieces;uint32_t rows,jobs;
} lie_row_gather_trace;
/* Byte gathering from borrowed immutable mapped/memory row sources. Groups
 * follow source-file insertion order; selected destination indices stay in
 * their original order, including duplicates. For count>=1024/workers>1 each
 * group is split into max(1,min(workers,rows_in_group/512)) balanced pieces.
 * Each job gathers one component into temporary rows, then scatters it to the
 * output. row_bytes selects either three nonempty components or a single
 * component with row_bytes[1..2] zero and empty source planes[1..2]. Groups
 * may also identify individual shards (BF16Table), even within one file.
 * No row sort/coalescing, I/O syscall,
 * model numerical forward, worker creation, per-call allocation or cache.
 * Source/mapping owner proves immutability and lifetime through all consumers. */
lie_status lie_row_gather_plan(uint32_t sources,uint32_t groups,const size_t row_bytes[3],uint32_t count,uint32_t workers,lie_row_gather_sizes *,lie_error *);
/* Layout/metadata/alias validation precedes any source or output access.
 * Caller scratch is aligned8 and holds group counts/positions/jobs/temporary
 * rows. Optional dispatcher consumes ALL jobs in one submission; it must
 * admit jobs_capacity and finish every invoked item before returning. */
lie_status lie_row_gather(const lie_row_source *,uint32_t sources,uint32_t groups,const size_t row_bytes[3],const lie_row_ref *,uint32_t count,uint32_t workers,
                         void *,size_t,void *,size_t,lie_row_gather_stats *,const lie_io_batch *,lie_error *);
/* Read-only submission witness from scratch of a successful gather with the
 * exact same plan. Borrowed views expire when scratch is reused. Contains the
 * actual per-job destination-index partitions, not a reconstructed algorithm. */
lie_status lie_row_gather_inspect(uint32_t sources,uint32_t groups,const size_t row_bytes[3],uint32_t count,uint32_t workers,
                                 const void *scratch,size_t,lie_row_gather_trace *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
