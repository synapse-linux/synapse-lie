/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_WEIGHT_SELECT_H
#define LIE_CUDA_WEIGHT_SELECT_H
#include "lie/cuda_gather.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    uint32_t abi_version,struct_bytes,source_rows,rows,columns,scalar_bytes,multiprocessors,max_grid_y;
    void *stream;
    lie_cuda_span input,indices,output,guard;
} lie_cuda_weight_select_args;
typedef enum {LIE_WSELECT_SMALL,LIE_WSELECT_GATHER,LIE_WSELECT_VECTORIZED} lie_cuda_weight_select_kind;
typedef struct {
    lie_cuda_weight_select_kind kind;
    uint32_t dimensions,block_threads,grid_x,grid_y;
    uint64_t input_bytes,index_bytes,output_bytes;
    lie_cuda_gather_sizes iterator;
} lie_cuda_weight_select_sizes;
/* Original contiguous first-dimension index_select on opaque BF16/U32 words
 * with I64 IDs. SmallIndex applies only to <=16 IDs and original 32-bit tensor
 * element math; otherwise original gather_out uses vectorized16 eligibility
 * or its generic128x8 kernel. Large byte iterators requiring split64 refuse.
 * SM/grid limits are actual admitted startup metadata, never queried here.
 * guard is borrowed immutable U32[1]; a nonzero value suppresses the kernel.
 * No allocation, CPU ID scan, readback, wait, event or State publication. */
lie_status lie_cuda_weight_select_plan(const lie_cuda_weight_select_args *,lie_cuda_weight_select_sizes *,lie_error *);
lie_status lie_cuda_weight_select_validate(const lie_cuda_weight_select_args *,lie_cuda_weight_select_sizes *,lie_error *);
lie_status lie_cuda_weight_select_enqueue(const lie_cuda_weight_select_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
