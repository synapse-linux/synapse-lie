/* SPDX-License-Identifier: MIT */
#ifndef LIE_NUCLEUS_H
#define LIE_NUCLEUS_H
#include "lie/executor.h"
#include "lie/sampling.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_NUCLEUS_ABI 1u
#define LIE_NUCLEUS_CANDIDATES 1024u
#define LIE_NUCLEUS_MAX_WORLD 16u
typedef struct lie_nucleus lie_nucleus;
typedef struct {
    uint32_t abi_version,struct_bytes,max_rows,max_world,max_candidates,physical_vocabulary;
    size_t metadata_budget_bytes;
} lie_nucleus_options;
typedef struct {int32_t token;double probability;} lie_nucleus_pick;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,world,count;
    const double *values; /* Completed scaled F64 candidates [world,rows,count]. */
    const int64_t *ids,*mass,*sums,*widths;
    uint64_t value_row_stride,value_rank_stride,integer_row_stride,integer_rank_stride;
    const uint64_t *positions;
    lie_sampling sampling;
    double min_p;
} lie_nucleus_args;
/* Exact original cuda.sampling._draw HOST rule, with GPU-produced scaled
 * F64 logits/I64 fixed-point masses. This is not a CPU neural forward or a
 * substitute for the original GPU _shares producer. Original packed I64
 * row/rank strides and contiguous F64 values need no extra HOST unpack copy.
 * Admission owns stable lexsort scratch and staged outputs; draw allocates
 * nothing. First equal value/ID wins, including cross-rank duplicates.
 * A row whose nucleus/min-p is not covered returns ready0 for the WHOLE
 * stream, preserving all picks; caller must produce original whole shards
 * and retry. Successful ready1 publishes all picks atomically. Refusal
 * preserves picks AND ready. Padding is (-inf,-1,0); real mass is0..2^40.
 * Caller serializes use and supplies completed, aligned/disjoint input loans.
 * No worker, device work, completion, RNG advancement or State publication. */
lie_status lie_nucleus_plan(const lie_nucleus_options *,size_t *,lie_error *);
lie_status lie_nucleus_create(const lie_nucleus_options *,lie_nucleus **,lie_error *);
lie_status lie_nucleus_draw(lie_nucleus *,const lie_nucleus_args *,lie_nucleus_pick *,uint32_t *ready,lie_error *);
void lie_nucleus_close(lie_nucleus **);
/* Original ceil(Fraction(binary64 top_p)*positive I64 total), without a
 * floating multiply/round or compiler extensions. Metadata only. */
lie_status lie_nucleus_need(double top_p,uint64_t total,uint64_t *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
