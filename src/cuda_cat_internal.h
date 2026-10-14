/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_CAT_INTERNAL_H
#define LIE_CUDA_CAT_INTERNAL_H
#include "lie/cuda_cat.h"
enum {LIE_CAT_VECTOR=0,LIE_CAT_ALIGNED=1,LIE_CAT_CONTIGUOUS=2,LIE_CAT_STRIDED=3};
typedef struct {uint32_t first,offset,max_elements,aligned,in_out_aligned;} lie_cuda_cat_cursor;
typedef struct {
    uint32_t first,count,offset,kind,grid_x,grid_y,block_x,max_elements,dimensions,trailing_size;
    uint32_t output_shape[2],output_stride[2];
} lie_cuda_cat_batch;
void lie_cuda_cat_cursor_init(const lie_cuda_cat_args *,const lie_cuda_cat_sizes *,lie_cuda_cat_cursor *);
int lie_cuda_cat_next_batch(const lie_cuda_cat_args *,const lie_cuda_cat_sizes *,lie_cuda_cat_cursor *,lie_cuda_cat_batch *);
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_cat_launch(const lie_cuda_cat_args *,const lie_cuda_cat_sizes *,const lie_cuda_cat_batch *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
