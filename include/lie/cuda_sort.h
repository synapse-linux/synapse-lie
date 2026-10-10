/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SORT_H
#define LIE_CUDA_SORT_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_SORT_ABI 1u
enum {LIE_CUDA_SORT_INPLACE=0,LIE_CUDA_SORT_OUT_OF_PLACE=1};
enum {LIE_CUDA_SORT_IDENTITY=0,LIE_CUDA_SORT_BITONIC=1,LIE_CUDA_SORT_WARP=2,
      LIE_CUDA_SORT_RADIX=3,LIE_CUDA_SORT_LARGE_SEGMENTS=4,
      LIE_CUDA_SORT_FULL_SEGMENTS=5,LIE_CUDA_SORT_SEGMENTED=6};
typedef struct {
    uint32_t rows,columns,scalar_bytes,descending,mode,kind,sort_size;
    uint32_t block_x,block_y,grid_x,grid_y,grid_z,segment_bits;
    int32_t key_dims,value_dims;
    uint64_t elements,input_bytes,values_bytes,indices_bytes;
    uint64_t reverse_offset,pairs_offset,discarded_offset,scratch_bytes;
} lie_cuda_sort_sizes;
typedef struct {
    uint32_t abi_version,struct_bytes,cub_version,rows,columns,scalar_bytes;
    uint32_t descending,mode,minimum_grid;
    uint64_t primary_bytes,segment_bytes;
} lie_cuda_sort_sdk_plan;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,columns,scalar_bytes,descending,mode;
    void *stream;
    lie_cuda_span input,values,indices,scratch,primary_scratch,segment_scratch,guard;
    lie_cuda_sort_sdk_plan sdk;
} lie_cuda_sort_args;
/* Original NVIDIA contiguous F32/F64 sort selectors and logical scratch.
 * INPLACE:1..4096 supplied key/I64 pairs; singleton is unchanged.
 * OUT_OF_PLACE:>4096 input keys -> sorted keys/row-column permutation, using
 * original stable backup sort. This does not gather existing top-k IDs.
 * minimum_grid is the admission query on the UNGUARDED original small kernel;
 * only bitonic/warp use it. No payload read or allocation; refusal is atomic. */
lie_status lie_cuda_sort_plan(uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,
    uint32_t,lie_cuda_sort_sizes *,lie_error *);
lie_status lie_cuda_sort_validate(const lie_cuda_sort_args *,lie_cuda_sort_sizes *,lie_error *);
/* Signed I64 keys: same eight-byte ABI1 geometry, distinct typed SDK queries/
 * launches. Use matching I64 prepare/validate/enqueue throughout. No conversion
 * to F64. Integer small-sort sentinels retain original min/max bounds. */
lie_status lie_cuda_sort_i64_validate(const lie_cuda_sort_args *,lie_cuda_sort_sizes *,lie_error *);
/* Admission-only original occupancy and CUB storage queries. Match exact
 * dtype/shape/direction/mode and SDK. No allocator, Torch or ATen runtime. */
lie_status lie_cuda_sort_prepare(uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,
    void *,lie_cuda_sort_sdk_plan *,lie_error *);
lie_status lie_cuda_sort_i64_prepare(uint32_t rows,uint32_t columns,uint32_t descending,uint32_t mode,
    void *,lie_cuda_sort_sdk_plan *,lie_error *);
/* C17 preserves separate original fill/pair/key/postprocess submissions.
 * No hot query/allocation/readback/worker/event/wait or State publication.
 * ALL loans are private sampling workspace, retained through retirement after
 * partial failure. Custom kernels obey guard; CUB can still access private
 * input/results/scratch. Guard is not an atomic output-preservation promise. */
lie_status lie_cuda_sort_enqueue(const lie_cuda_sort_args *,lie_error *);
lie_status lie_cuda_sort_i64_enqueue(const lie_cuda_sort_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
