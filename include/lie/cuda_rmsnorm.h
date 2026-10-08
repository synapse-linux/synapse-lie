/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_RMSNORM_H
#define LIE_CUDA_RMSNORM_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
enum { LIE_RMS_NUMERIC=1u,LIE_RMS_UPSTREAM=2u };
typedef struct {
    uint32_t abi_version,struct_bytes,rows,dims,group,input_stride;
    float epsilon;void *stream;
    lie_cuda_span input,scale,output,sums,status,upstream_status;
} lie_cuda_rmsnorm_args;
typedef struct {
    uint32_t group,block,warps;
    uint64_t input,scale,output,sums;
} lie_cuda_rmsnorm_sizes;
/* BF16 input/output, F32 scale and group32 sums of the rounded output.
 * group=0 normalizes the whole row; otherwise each group has its own RMS.
 * group is a multiple of32 in [1024,65536], dims<=524288 and divisible by
 * group, stride>=dims; odd input strides remain admitted. BF16 spans require
 * two-byte alignment, F32 spans four-byte alignment. Captured original MTP
 * groups are2560 and10240; packed transport preserves these loan contracts.
 * All used extents are disjoint, including mandatory mutable U32 status and
 * optional immutable U32 upstream status. No allocation, wait or CPU forward. */
lie_status lie_cuda_rmsnorm_layout(const lie_cuda_rmsnorm_args *,lie_cuda_rmsnorm_sizes *,lie_error *);
lie_status lie_cuda_rmsnorm_validate(const lie_cuda_rmsnorm_args *,lie_cuda_rmsnorm_sizes *,lie_error *);
lie_status lie_cuda_rmsnorm_enqueue(const lie_cuda_rmsnorm_args *,lie_error *);
typedef struct {
    uint32_t abi_version,struct_bytes,rows,dims,streams;
    void *stream;
    lie_cuda_span embedding,hidden,output,status,upstream_status;
} lie_cuda_stream_add_args;
typedef struct { uint64_t embedding,hidden,output; } lie_cuda_stream_add_sizes;
/* BF16 output[r,s,d] is embedding[r,d]+hidden[r,s,d], rounded to BF16.
 * The selected CUDA body uses the original packed add.bf16x2 lowering.
 * BF16 spans require two-byte alignment; packed transport retains a fallback.
 * dims multiple256<=65536, streams1/2/4/8. Disjoint loans and U32 status/guard.
 * Both APIs reset status on the borrowed queue. A nonzero upstream suppresses
 * operand access/output writes; numeric failure invalidates the candidate.
 * Success means enqueued. Retain every loan through completion or checked drain
 * on failures/cancellation too; only completed status0 permits consumption. */
lie_status lie_cuda_stream_add_layout(const lie_cuda_stream_add_args *,lie_cuda_stream_add_sizes *,lie_error *);
lie_status lie_cuda_stream_add_validate(const lie_cuda_stream_add_args *,lie_cuda_stream_add_sizes *,lie_error *);
lie_status lie_cuda_stream_add_enqueue(const lie_cuda_stream_add_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
