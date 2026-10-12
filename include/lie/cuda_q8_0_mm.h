/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_Q8_0_MM_H
#define LIE_CUDA_Q8_0_MM_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_Q8_0_MM_ABI 4u
/* Direct GGML Q8_0 matmul. X is BF16 [M,K], weights are original Q8_0
 * [N,K] rows (K/32 blocks of 34 bytes), output is contiguous [M,N]. For N>=64,
 * M<=128 uses a 16x16/32 two/four-warp-local split-K Tensor Core tile when
 * selected by the shape policy, otherwise 16x64; M>128 selects 128x128 for
 * N>=128/K64-aligned shapes, retaining 128x64 for other eligible shapes. When
 * the caller supplies `partials`, a shape-selected cross-CTA split-K path can
 * use up to 32 slices and reduces F32 partials in slice order into output.
 * Eligible BM16 with 2..8 slices reduces in a hardware cluster, leaving the
 * required partial loan untouched; other shapes retain buffered reduction.
 * Narrower outputs keep the scalar four/sixteen-row kernels. Short-row Tensor
 * Core decode paths multiply exact signed Q8 integers, then apply the original
 * F16 scale in K32 group order (Q8_0 bias is zero). Prefill separately rounds
 * each original q*d weight to one BF16 operand and retains one FP32 K chain.
 * Both use lane registers and swizzled activation staging. Wide prefill reuses each weight fragment across
 * M16 tiles within each warp and maps blocks in L2 row bands. Wider tile
 * selection retains the preceding split-K policy and reduction order. Decode
 * and prefill algorithms are separate specializations; qualification and any
 * performance acceptance must be reported independently for each path.
 * The checkpoint remains Q8_0 in place, with no persistent
 * dequantized or repacked dense-weight format. */
typedef struct {
    uint32_t abi_version,struct_bytes,m,n,k,input_stride,output_f32;
    void *stream;
    lie_cuda_span x,weights,output,partials;
} lie_cuda_q8_0_mm_args;
typedef struct {
    uint64_t input_bytes,weight_bytes,output_bytes,partials_bytes;
    uint32_t rows_per_cta,grid_m,grid_n,split_k;
} lie_cuda_q8_0_mm_sizes;
/* Returns the optional cross-CTA scratch size for this projection shape. */
lie_status lie_cuda_q8_0_mm_partial_bytes(uint32_t m,uint32_t n,uint32_t k,
    uint64_t *bytes,uint32_t *split_k,lie_error *);
/* Metadata-only planning/validation. Calls enqueue work on the borrowed stream;
 * buffers and stream must outlive actual completion. No allocation or host wait. */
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
