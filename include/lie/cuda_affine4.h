/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_AFFINE4_H
#define LIE_CUDA_AFFINE4_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Loading primitive: native raw MLX U32[N,K/8], BF16 scales/biases[N,K/32]
 * to BF16[N,K]. It expands selected small dense weights, not expert tables.
 * Does not repack or requantize the original quantized matrices. */
typedef struct {
    uint32_t abi_version,struct_bytes,rows,columns;
    void *stream;lie_cuda_span words,scales,biases,output;
} lie_cuda_affine4_expand_args;
typedef struct { uint64_t words,parameters,output; } lie_cuda_affine4_expand_sizes;
lie_status lie_cuda_affine4_expand_layout(const lie_cuda_affine4_expand_args *,lie_cuda_affine4_expand_sizes *,lie_error *);
lie_status lie_cuda_affine4_expand_validate(const lie_cuda_affine4_expand_args *,lie_cuda_affine4_expand_sizes *,lie_error *);
/* BF16(q*scale+bias), with explicit F32 FMA. No allocation or host wait.
 * All spans disjoint, borrowed until completion. No CPU dequantization. */
lie_status lie_cuda_affine4_expand_enqueue(const lie_cuda_affine4_expand_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
