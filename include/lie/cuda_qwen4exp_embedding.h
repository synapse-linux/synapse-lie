/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_EMBEDDING_H
#define LIE_CUDA_QWEN4EXP_EMBEDDING_H
#include "lie/cuda_qwen4exp_weights.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_EMBEDDING_ABI 1u
enum { LIE_QWEN4EXP_EMBEDDING_ID=1u,LIE_QWEN4EXP_EMBEDDING_NUMERIC=2u,
       LIE_QWEN4EXP_EMBEDDING_UPSTREAM=4u };
typedef struct {
    uint32_t abi_version,struct_bytes,rows,vocabulary,hidden,copies;
    void *stream;
    lie_cuda_qwen4exp_tensor_view table;
    lie_cuda_span ids,output,status,upstream_status;
} lie_cuda_qwen4exp_embedding_args;
typedef struct {
    uint64_t table_bytes,row_bytes,ids_bytes,output_bytes,status_bytes;
} lie_cuda_qwen4exp_embedding_sizes;

/* Direct token lookup in the original GGUF encoding. Q8_0 blocks and
 * F16/BF16/F32 rows are converted only to BF16 activations and repeated over
 * the four hyper-connection streams; resident weights are never repacked.
 * Invalid IDs leave that row untouched. A nonzero optional upstream U32
 * suppresses every read/write. The caller must inspect status after stream
 * completion before using H. This primitive performs no host-side lookup,
 * allocation, wait or publication. */
lie_status lie_cuda_qwen4exp_embedding_plan(
    const lie_cuda_qwen4exp_embedding_args *,lie_cuda_qwen4exp_embedding_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_embedding_validate(
    const lie_cuda_qwen4exp_embedding_args *,lie_cuda_qwen4exp_embedding_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_embedding_enqueue(
    const lie_cuda_qwen4exp_embedding_args *,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
