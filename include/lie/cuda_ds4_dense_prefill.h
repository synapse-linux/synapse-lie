/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_DS4_DENSE_PREFILL_H
#define LIE_CUDA_DS4_DENSE_PREFILL_H
#include "lie/cuda_qmm.h"
#include "lie/gguf.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_DS4_DENSE_ABI 1u
#define LIE_CUDA_DS4_BLAS_WORKSPACE_BYTES (UINT64_C(32)*1024u*1024u)
enum { LIE_DS4_DENSE_SOURCE=0, LIE_DS4_DENSE_PEDANTIC=1 };
enum { LIE_DS4_DENSE_F16_COMPONENTS=1, LIE_DS4_DENSE_Q8_COMPONENTS=2,
       LIE_DS4_DENSE_F32_PRODUCT=3 };
typedef struct {
    uint32_t kind,weight_tile;
    uint64_t weight_bytes,x_bytes,output_bytes,scratch_bytes;
    uint64_t x_hi,x_lo,x_scale,w_hi,w_lo,w_scale,result;
} lie_cuda_ds4_dense_sizes;
typedef struct {
    uint32_t abi_version,struct_bytes;
    uint32_t m,n,k,input_stride,weight_type,output_f32,precision;
    void *stream,*handle;
    lie_cuda_span x,weights,output,scratch,guard;
} lie_cuda_ds4_dense_args;

/* Donor dense_f16_blas/dense_q8_blas/dense_blas, for prompt rows >=32.
 * C17 owns the admission and all scratch. The model owner creates one cuBLAS
 * handle before forward and destroys it after all consumers have retired.
 * No global/TLS handle, model expansion or hot-path device allocation.
 * SOURCE uses the donor's scaled two/three-product F16/Q8 decomposition;
 * PEDANTIC retains its bounded decoded-F32 fallback. Q4_0 always uses that
 * donor fallback, with original signed block scales and no requantization.
 * Activations are exact
 * expansions of LIE BF16 loans; only the final output may round to BF16. */
lie_status lie_cuda_ds4_dense_plan(uint32_t m,uint32_t n,uint32_t k,
    uint32_t type,uint32_t precision,lie_cuda_ds4_dense_sizes *,lie_error *);
lie_status lie_cuda_ds4_dense_validate(const lie_cuda_ds4_dense_args *,
    lie_cuda_ds4_dense_sizes *,lie_error *);
/* Pre-binding operand check: handle/scratch are not yet borrowed. Never
 * authorizes enqueue; full validation remains mandatory after binding. */
lie_status lie_cuda_ds4_dense_validate_operands(const lie_cuda_ds4_dense_args *,
    lie_cuda_ds4_dense_sizes *,lie_error *);
lie_status lie_cuda_ds4_dense_handle_create(void **,lie_error *);
lie_status lie_cuda_ds4_dense_handle_close(void **,lie_error *);
lie_status lie_cuda_ds4_dense_enqueue(const lie_cuda_ds4_dense_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
