/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_SLOT_CHECKPOINT_H
#define LIE_CUDA_QWEN4EXP_SLOT_CHECKPOINT_H

#include "lie/cuda_qwen4exp_runtime.h"

/* Owner only. Borrow one retired State for synchronous transfer. The view
 * expires before the next dispatch, recycle or close. Position zero checks
 * an empty destination. The physical slot is never serialized. */
lie_status lie_cuda_qwen4exp_runtime_checkpoint_slot(
    lie_cuda_qwen4exp_runtime *,uint32_t slot,uint32_t position,
    lie_cuda_qwen_state **,lie_error *);
/* After restoring this slot's State, publish its head for normal selection. */
lie_status lie_cuda_qwen4exp_runtime_checkpoint_slot_logits_write(
    lie_cuda_qwen4exp_runtime *,uint32_t slot,uint32_t position,
    const float *,size_t,lie_error *);

#endif
