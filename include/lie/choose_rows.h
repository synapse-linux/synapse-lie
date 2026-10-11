/* SPDX-License-Identifier: MIT */
#ifndef LIE_CHOOSE_ROWS_H
#define LIE_CHOOSE_ROWS_H
#include "lie/executor.h"
#include "lie/sampling.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CHOOSE_ROWS_ABI 1u
typedef struct lie_choose_rows lie_choose_rows;
typedef struct {
    uint32_t abi_version,struct_bytes,max_rows,max_candidates,physical_vocabulary;
    size_t metadata_budget_bytes;
} lie_choose_rows_options;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,candidates;
    const float *values;
    const int64_t *ids; /* NULL means original broadcast arange(candidates). */
    uint64_t value_row_stride,id_row_stride; /* Elements; ID stride0 broadcasts. */
    const uint64_t *positions;
    lie_sampling sampling;
    double min_p;
} lie_choose_rows_args;
/* Original NumPy choose_rows HOST consumer, not a CPU model forward. Plans
 * bounded reusable C17 storage, including complete candidate-index order and
 * original stable indirect sort scratch. No Python/NumPy runtime dependency. */
lie_status lie_choose_rows_plan(const lie_choose_rows_options *,size_t *,lie_error *);
lie_status lie_choose_rows_create(const lie_choose_rows_options *,lie_choose_rows **,lie_error *);
/* Original I64 stable ID sort, F32 stable negative-value sort, take/prefix/F64
 * division, keyed score, optional exact-order probabilities/prefix mask,
 * min_p score mask and first-index argmax. No heap selection or early removal
 * of -infinity candidates. Original NaN/upper-midpoint score behavior remains.
 * Full-row arange and strided completed packets are accepted. Positions are
 * absolute RNG positions with original Python integer-sequence dtype inference
 * before uniform_rows (mixed I64/U64 promotes through F64). No allocation/
 * device/State/token publication.
 * Invalid input leaves every output unchanged. Exclusive caller use; all
 * input/output loans disjoint from owned storage, output disjoint from input.
 * Empty row cohorts are accepted. No GPU producer qualification follows. */
lie_status lie_choose_rows_draw(lie_choose_rows *,const lie_choose_rows_args *,int32_t *,lie_error *);
void lie_choose_rows_close(lie_choose_rows **);
#ifdef __cplusplus
}
#endif
#endif
