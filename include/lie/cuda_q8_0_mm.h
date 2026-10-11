/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_Q8_0_MM_H
#define LIE_CUDA_Q8_0_MM_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_Q8_0_MM_ABI 2u
/* Direct GGML Q8_0 matmul. X is BF16 [M,K], weights are original Q8_0
 * [N,K] rows (K/32 blocks of 34 bytes), output is contiguous [M,N]. A CTA
 * reuses each decoded weight across four rows for small M and sixteen rows for
 * prefill M>=16. The
 * operation reads the quantized checkpoint bytes in place; it does not stage
 * or repack dense weights to Q2, affine4, or a second persistent format. */
typedef struct {
    uint32_t abi_version,struct_bytes,m,n,k,input_stride,output_f32;
    void *stream;
    lie_cuda_span x,weights,output;
} lie_cuda_q8_0_mm_args;
typedef struct {
    uint64_t input_bytes,weight_bytes,output_bytes;
    uint32_t rows_per_cta,grid_m,grid_n;
} lie_cuda_q8_0_mm_sizes;
/* Metadata-only planning/validation. Calls enqueue work on the borrowed stream;
 * buffers and stream must outlive actual completion. No allocation or fallback. */
lie_status lie_cuda_q8_0_mm_plan(const lie_cuda_q8_0_mm_args *,lie_cuda_q8_0_mm_sizes *,lie_error *);
lie_status lie_cuda_q8_0_mm_validate(const lie_cuda_q8_0_mm_args *,lie_cuda_q8_0_mm_sizes *,lie_error *);
lie_status lie_cuda_q8_0_mm_enqueue(const lie_cuda_q8_0_mm_args *,lie_error *);
/* Guarded variant preserves every output byte when the immutable device U32
 * status is nonzero. The guard must be disjoint from all matrix operands. */
lie_status lie_cuda_q8_0_mm_guard_validate(const lie_cuda_q8_0_mm_args *,lie_cuda_span,lie_cuda_q8_0_mm_sizes *,lie_error *);
lie_status lie_cuda_q8_0_mm_guarded_enqueue(const lie_cuda_q8_0_mm_args *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
