/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_KEPT_H
#define LIE_CUDA_MODELOPT_KEPT_H
#include "lie/cuda_modelopt_commit.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_KEPT_ABI 1u
/* One retained State.snapshot payload. Cache rows stay in the same State,
 * exactly as TensorFold's snapshot/restore contract requires. The caller
 * owns all spans and HOST history until the queued completion retires. */
typedef struct {
    uint32_t abi_version,struct_bytes,row,position,history_rows,history_capacity;
    lie_cuda_span recurrent,convolution,ple_tail;
    int64_t *history;
} lie_cuda_modelopt_kept_point;
lie_status lie_cuda_modelopt_kept_validate(
    const lie_cuda_modelopt_commit_args *,const lie_cuda_modelopt_compute_args *,
    const lie_cuda_modelopt_kept_point *,lie_error *);
/* After compute and before full-chunk commit: Cut has already written the
 * recurrent/convolution prefix per linear layer. Clone and shift the PLE
 * tail and record pre-commit history at row. Boundary snapshot follows the
 * commit and clones the selected recurrent bank and all State windows. */
lie_status lie_cuda_modelopt_kept_interior_enqueue(
    const lie_cuda_modelopt_commit_args *,const lie_cuda_modelopt_compute_args *,
    lie_cuda_modelopt_kept_point *,lie_error *);
lie_status lie_cuda_modelopt_kept_boundary_enqueue(
    const lie_cuda_modelopt_commit_args *,const lie_cuda_modelopt_compute_args *,
    lie_cuda_modelopt_kept_point *,lie_error *);
/* Copy a completed point to independently owned device spans and HOST history
 * on the same CUDA queue. This copies State.snapshot payload only; attention
 * cache-prefix rows still need the separate cache-owner contract. */
lie_status lie_cuda_modelopt_kept_clone_enqueue(
    const lie_cuda_modelopt_kept_point *source,
    lie_cuda_modelopt_kept_point *destination,void *stream,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
