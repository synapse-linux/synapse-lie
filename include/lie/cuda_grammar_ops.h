/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GRAMMAR_OPS_H
#define LIE_CUDA_GRAMMAR_OPS_H
#include "lie/cuda_gather.h"
#ifdef __cplusplus
extern "C" {
#endif
enum {LIE_GPOINT_ARANGE_U8,LIE_GPOINT_SHIFT_U8,LIE_GPOINT_AND_U8,LIE_GPOINT_CAST_BOOL,
    LIE_GPOINT_COPY_BOOL,LIE_GPOINT_FILL_BOOL,LIE_GPOINT_NOT_BOOL,LIE_GPOINT_COPY_BF16,LIE_GPOINT_MASK_BF16};
enum {LIE_GPOINT_VECTOR,LIE_GPOINT_UNROLLED,LIE_GPOINT_LEGACY,LIE_GPOINT_CAST_LEGACY,LIE_GPOINT_RANGE,LIE_GPOINT_MEMCPY};
typedef struct {
    uint32_t abi_version,struct_bytes,op,rows,columns;
    uint64_t input_row_stride,output_row_stride; /* 0: contiguous */
    void *stream;
    lie_cuda_span inputs[2],output,guard;
} lie_cuda_grammar_point_args;
typedef struct {
    uint32_t op,arity,scalar_bytes[3],kind,dimensions,block_threads,thread_work,vector_size,grid_x;
    uint64_t elements,bytes[3];
    int64_t shape[2],strides[3][2];
} lie_cuda_grammar_point_sizes;
/* Original separate Torch9186a08b2c grammar operations: U8 shift/AND, bool
 * conversion/inversion/fill/copy and BF16 clone/masked_fill_. C17 owns original
 * iterator reorder/coalescing,32-bit eligibility, alignment/dispatch. Strided
 * cast uses original128x4 dynamic legacy; U8/BOOL/BF16 nocast legacy also128x4.
 * Same-dtype contiguous copies retain original cudaMemcpyAsync rather than
 * inventing a numerical copy kernel. ARANGE retains original64x1/int64 acc.
 * Only exact BF16 masked_fill_ output/input0 alias is allowed; no other alias.
 * No allocation, query, completion, wait, worker or CPU numerical operation. */
lie_status lie_cuda_grammar_point_plan(const lie_cuda_grammar_point_args *,lie_cuda_grammar_point_sizes *,lie_error *);
lie_status lie_cuda_grammar_point_validate(const lie_cuda_grammar_point_args *,lie_cuda_grammar_point_sizes *,lie_error *);
lie_status lie_cuda_grammar_point_enqueue(const lie_cuda_grammar_point_args *,lie_error *);
typedef struct {
    uint32_t abi_version,struct_bytes,put,source_rows,rows,columns,max_grid_y;
    void *stream;
    lie_cuda_span input,indices,output,guard;
} lie_cuda_grammar_index_args;
typedef struct {
    uint32_t vectorized,block_threads,thread_work,grid_x,grid_y;
    uint64_t input_bytes,index_bytes,output_bytes;
    lie_cuda_gather_sizes iterator;
} lie_cuda_grammar_index_sizes;
/* Original rows[index] / nonaccumulating rows[index]=values, I64 indices and
 * opaque BF16. Gather preserves original vectorized16 eligibility/negative
 * indices; generic gather and scatter retain original IndexKernel128x4, not
 * index_select/ScatterGather substitutes. max_grid_y is admitted hardware
 * metadata. Split64-bit TensorIterator byte-offset cases explicitly refuse.
 * Owner supplies distinct sorted indices; no HOST DEVICE index readback. */
lie_status lie_cuda_grammar_index_plan(const lie_cuda_grammar_index_args *,lie_cuda_grammar_index_sizes *,lie_error *);
lie_status lie_cuda_grammar_index_validate(const lie_cuda_grammar_index_args *,lie_cuda_grammar_index_sizes *,lie_error *);
lie_status lie_cuda_grammar_index_enqueue(const lie_cuda_grammar_index_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
