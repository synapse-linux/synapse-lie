/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_HEAD_H
#define LIE_CUDA_QWEN4EXP_HEAD_H
#include "lie/cuda_qwen4exp_hc_readout.h"
#include "lie/cuda_qwen4exp_weights.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_HEAD_ABI 3u
typedef struct {
    uint32_t abi_version,struct_bytes,output_f32;
    const lie_qwen4exp_gguf *model;
    const lie_cuda_qwen4exp_weights *weights;
    /* The caller points H/PSS at the exact rows to finish. The head binds
     * output_hc_{norm,down,up} from the catalogue; has_inject must be zero. */
    lie_cuda_qwen4exp_hc_readout_args mixer;
    lie_cuda_span logits;
} lie_cuda_qwen4exp_head_args;
typedef struct {
    lie_cuda_qwen4exp_hc_readout_sizes mixer;
    uint64_t logits_bytes,output_weight_bytes;
} lie_cuda_qwen4exp_head_sizes;

/* TensorFold finish: final no-injection HC readout, then the original typed
 * vocabulary projection (Q8_0 remains Q8_0). Row selection is explicit in
 * mixer.H/PSS, so prefill callers may pass only the final prompt row. This
 * submits work only; the owner checks prior statuses and completion before
 * sampling or publishing logits. */
lie_status lie_cuda_qwen4exp_head_validate(const lie_cuda_qwen4exp_head_args *,
    lie_cuda_qwen4exp_head_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_head_enqueue(const lie_cuda_qwen4exp_head_args *,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
