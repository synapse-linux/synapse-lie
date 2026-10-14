/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_REDUCE_GEOMETRY_H
#define LIE_CUDA_REDUCE_GEOMETRY_H
#include "lie/cuda_row_reduce.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    uint32_t input_dims,output_dims;
    uint64_t input_stride_bytes,output_stride_bytes,input_row_stride_bytes;
} lie_cuda_reduce_calculators;
lie_status lie_cuda_reduce_calculators_plan(uint32_t,uint32_t,uint32_t,uint32_t,
    lie_cuda_reduce_calculators *,lie_error *);
typedef struct {
    lie_cuda_row_reduce_config config;
    uint64_t global_bytes,semaphore_bytes;
    uint32_t shared_bytes;
} lie_cuda_reduce_geometry;
lie_status lie_cuda_reduce_geometry_plan(uint32_t,uint32_t,uint32_t,uint32_t,
    const lie_cuda_row_reduce_device *,lie_cuda_reduce_geometry *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
