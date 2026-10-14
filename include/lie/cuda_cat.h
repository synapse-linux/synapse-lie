/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_CAT_H
#define LIE_CUDA_CAT_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_CAT_ABI 1u
typedef struct {
    lie_cuda_span data;
    uint32_t rows,columns,row_broadcast;
} lie_cuda_cat_input;
typedef struct {
    uint32_t abi_version,struct_bytes,scalar_bytes,dimension,count,multiprocessors;
    const lie_cuda_cat_input *inputs;
    void *stream;
    lie_cuda_span output,guard;
} lie_cuda_cat_args;
typedef struct {
    uint32_t rows,columns,count,dimension,scalar_bytes,all_contiguous,batch_size,batches;
    uint64_t elements,output_bytes;
} lie_cuda_cat_sizes;
/* Original NVIDIA cat of 2-D equal-width scalar domains2/4/8 on axis0 or1.
 * Input rows/columns can be empty; broadcast rows implement expanded shard
 * width without materialization. Read-only input regions may overlap. Result
 * and guard must be disjoint from each other and every consumed input extent.
 * HOST descriptors are borrowed/immutable through enqueue return. Original
 * signed32 ELEMENT indexing domain (not TensorIterator byte indexing).
 * Shape/planning reads no payload/allocates nothing; refusal is atomic. */
lie_status lie_cuda_cat_plan(const lie_cuda_cat_args *,lie_cuda_cat_sizes *,lie_error *);
lie_status lie_cuda_cat_validate(const lie_cuda_cat_args *,lie_cuda_cat_sizes *,lie_error *);
/* Original batched dispatch: contiguous128-input metadata or noncontiguous
 *64-input stride metadata, vectorized16-byte, aligned-load16/8-byte,
 * scalar-contiguous and strided kernels. Prefix alignment, maximum elements
 * and dimension offsets persist across batches exactly as parallel_cat.
 * All bindings validate BEFORE first submission. No allocation/query/readback/
 * event/worker/wait or accepted State publication. Caller owns every used loan
 * through completion/failed drain; private output is not atomic. */
lie_status lie_cuda_cat_enqueue(const lie_cuda_cat_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
