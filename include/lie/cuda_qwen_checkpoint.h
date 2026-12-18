/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_CHECKPOINT_H
#define LIE_CUDA_QWEN_CHECKPOINT_H
#include "lie/cuda_qwen_state.h"
#include "lie/state.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Complete accepted text-prefill state for the Qwen4Exp CUDA executor.
 * Model components remain individually typed in the shared C17 state layout.
 * Only the accepted recurrent/convolution/PLE bank is live at a completed
 * frontier; the next window overwrites the other bank. No decode-pending GDN
 * cycle, MTP or vision state is accepted by this v2 transfer. The caller owns
 * tokens, logits and semantic scope sections. */
#define LIE_CUDA_QWEN_CHECKPOINT_VERSION 2u
lie_status lie_cuda_qwen_checkpoint_extend(lie_state_layout *,
    const lie_qwen_mlx_config *,uint32_t kv_bits,lie_error *);
lie_status lie_cuda_qwen_checkpoint_read(lie_cuda_qwen_state *,
    const lie_state_layout *,void *,size_t,lie_error *);
/* Capture a Q2 C1 text-prefill checkpoint with the eligible host transport. */
lie_status lie_cuda_qwen_checkpoint_read_q2_c1(lie_cuda_qwen_state *,
    const lie_state_layout *,void *,size_t,lie_error *);
lie_status lie_cuda_qwen_checkpoint_write(lie_cuda_qwen_state *,
    const lie_state_layout *,const void *,size_t,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
