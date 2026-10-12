/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_GDN_H
#define LIE_CUDA_QWEN4EXP_GDN_H
#include "lie/cuda_gdn.h"
#include "lie/cuda_qwen4exp_linear.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_GDN_ABI 4u
typedef struct {
    uint32_t abi_version,struct_bytes,rows,input_stride;
    void *stream;
    lie_cuda_qwen4exp_tensor_view qkv,gate,beta,alpha;
    lie_cuda_qwen4exp_tensor_view convolution,a_log,dt_bias,norm,output;
    lie_cuda_span x;
    /* Contiguous BF16 scratch for the four independent source projections. */
    lie_cuda_span projected;
    lie_cuda_span packed_projection;
    lie_cuda_span value_output;
    lie_cuda_span branch_output;
    /* Sticky U32; receives nonfinite candidate-state, convolution or final-row
     * output faults and is included in the full-forward status OR. */
    lie_cuda_span status;
    lie_cuda_span q8_partials;
    /* Caller-owned recurrent/convolution state and scratch. Projection,
     * parameters, and value output are supplied by this operator. */
    lie_cuda_gdn_args gdn;
    /* 0 retains four projections plus pack. 1 requires adjacent raw views:
     * homogeneous Q8 projects directly; Q8 qkv/z plus F32 beta/alpha uses
     * two typed projections and pack, preserving original encodings. */
    uint32_t projection_fused;
} lie_cuda_qwen4exp_gdn_args;
typedef struct {
    uint32_t projection_width,channels,value_width;
    uint64_t input_bytes,projected_bytes,packed_projection_bytes;
    uint64_t value_output_bytes,branch_output_bytes;
} lie_cuda_qwen4exp_gdn_sizes;

/* The 36 recurrent Qwen4Exp layers keep each dense projection in its original
 * GGUF encoding (Q8_0 matrices and supported F32/F16/BF16 parameters), produce
 * the BF16 GDN row, run LIE's existing TensorFold-derived GDN CUDA chain, then
 * apply the original output projection.
 * Caller owns all buffers, recurrent state banks, sticky status and stream
 * until completion. Standalone callers zero status before each window; the
 * full-forward composer resets every GDN status before submitting model work.
 * Only DECODE and PREFILL are accepted; commit/replay remains state-owner work. */
lie_status lie_cuda_qwen4exp_gdn_plan(const lie_cuda_qwen4exp_gdn_args *,
    lie_cuda_qwen4exp_gdn_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_gdn_validate(const lie_cuda_qwen4exp_gdn_args *,
    lie_cuda_qwen4exp_gdn_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_gdn_enqueue(const lie_cuda_qwen4exp_gdn_args *,
    lie_error *);
/* Clear one recurrent status word on its stream. The full-forward composer
 * queues this for every recurrent layer before submitting any layer work. */
lie_status lie_cuda_qwen4exp_gdn_status_reset_enqueue(void *stream,
    lie_cuda_span status,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
