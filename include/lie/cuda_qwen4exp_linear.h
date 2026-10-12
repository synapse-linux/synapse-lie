/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_LINEAR_H
#define LIE_CUDA_QWEN4EXP_LINEAR_H
#include "lie/cuda_qwen4exp_weights.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Dense projection bridge: GGUF [K,N] descriptors map to CUDA row-major
 * [N,K] operators; rank-one [K] vectors map to one output row. Q8_0 is
 * consumed directly, BF16 uses the shared tensor-core operator, and F16/F32
 * tensors use direct source-format loads and transient Tensor Core tiles for
 * wide projections. Unsupported types fail. */
lie_status lie_cuda_qwen4exp_dense_mm_enqueue(
    const lie_cuda_qwen4exp_tensor_view *,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_error *);
/* Performs the same dispatch and operand checks without enqueueing work. */
lie_status lie_cuda_qwen4exp_dense_mm_validate(
    const lie_cuda_qwen4exp_tensor_view *,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_error *);
/* Workspace-aware variants borrow one reusable F32 cross-CTA split-K span for
 * Q8_0/BF16/F16/F32 projections. An empty span keeps the standalone policy. */
lie_status lie_cuda_qwen4exp_dense_mm_enqueue_with_partials(
    const lie_cuda_qwen4exp_tensor_view *,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span partials,lie_error *);
lie_status lie_cuda_qwen4exp_dense_mm_validate_with_partials(
    const lie_cuda_qwen4exp_tensor_view *,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span partials,lie_error *);
/* Immutable status-guarded projection. The guarded path currently accepts
 * original Q8_0 weights, which is the Qwen3.8 Antirez dense-matrix format. */
lie_status lie_cuda_qwen4exp_dense_mm_guarded_enqueue(
    const lie_cuda_qwen4exp_tensor_view *,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span upstream_status,lie_error *);
lie_status lie_cuda_qwen4exp_dense_mm_guarded_validate(
    const lie_cuda_qwen4exp_tensor_view *,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span upstream_status,lie_error *);
lie_status lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials(
    const lie_cuda_qwen4exp_tensor_view *,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span upstream_status,lie_cuda_span partials,lie_error *);
lie_status lie_cuda_qwen4exp_dense_mm_guarded_validate_with_partials(
    const lie_cuda_qwen4exp_tensor_view *,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span upstream_status,lie_cuda_span partials,lie_error *);
/* Explicit per-window phase, independent of M or final-head row slicing.
 * mode is LIE_CUDA_QMM_DECODE/PREFILL; no TLS or stream-global mode exists. */
lie_status lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span partials,uint32_t mode,lie_error *);
lie_status lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span partials,uint32_t mode,lie_error *);
lie_status lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span upstream_status,lie_cuda_span partials,uint32_t mode,lie_error *);
lie_status lie_cuda_qwen4exp_dense_mm_guarded_validate_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span upstream_status,lie_cuda_span partials,uint32_t mode,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
