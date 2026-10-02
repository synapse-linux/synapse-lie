/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_EMBEDDING_H
#define LIE_CUDA_EMBEDDING_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_EMBEDDING_ABI 1u
enum { LIE_EMBEDDING_ID=1u,LIE_EMBEDDING_NUMERIC=2u,LIE_EMBEDDING_UPSTREAM=4u };
typedef struct {
    uint32_t abi_version,struct_bytes,rows,vocab,dims,copies;
    void *stream;
    lie_cuda_span ids,words,scales,biases,output,status,upstream_status;
} lie_cuda_embedding_args;
typedef struct { uint64_t ids,words,parameters,output; } lie_cuda_embedding_sizes;
/* I32 ids[rows], raw affine4/group32 U32[vocab,dims/8], BF16 scales/biases,
 * BF16 output[rows,copies,dims]. Copies 1,2,4,8; dims multiple32 <=65536.
 * All spans disjoint. Optional upstream_status is empty or immutable U32[1].
 * Status is U32[1], reset on the borrowed stream for every submission. */
lie_status lie_cuda_embedding_layout(const lie_cuda_embedding_args *,lie_cuda_embedding_sizes *,lie_error *);
lie_status lie_cuda_embedding_validate(const lie_cuda_embedding_args *,lie_cuda_embedding_sizes *,lie_error *);
/* GPU lookup only; no expansion of the vocabulary, CPU forward, allocation,
 * host wait or publication. Invalid ID leaves that row untouched, upstream
 * fault leaves all output untouched without reading IDs/weights. Numerical
 * failure leaves the offending group32 untouched; other groups may be dirty.
 * Require completion AND status zero before consuming candidate output. */
lie_status lie_cuda_embedding_enqueue(const lie_cuda_embedding_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
