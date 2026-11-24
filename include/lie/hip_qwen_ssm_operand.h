/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_SSM_OPERAND_H
#define LIE_HIP_QWEN_SSM_OPERAND_H
#include "lie/qwen_ssm_operand.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Enqueue only: 0 accepted, -1 invalid before enqueue, -3 HIP error.
 * Pack is model preparation, not per-request work. Publish the immutable
 * operand only after successful completion, and retire graph consumers before
 * freeing it. The caller owns the stream, allocation, budget and completion. */
int lie_hip_qwen_ssm_operand_pack(const void *source,size_t source_bytes,
    void *operand,size_t operand_bytes,const lie_qwen_ssm_operand_plan *,
    void *stream);
int lie_hip_qwen_ssm_operand_apply(const lie_qwen_ssm_operand_io *,
    const lie_qwen_ssm_operand_plan *,void *stream);
/* Diagnostic only. Pack with lie_hip_qwen_q8_planar_pack once, publish after
 * completion, then borrow the immutable mirror across prefill consumers. */
#if defined(LIE_QWEN_SSM_PLANAR_DIAGNOSTIC) && LIE_QWEN_SSM_PLANAR_DIAGNOSTIC
int lie_hip_qwen_ssm_planar_apply(const lie_qwen_ssm_operand_io *,
    const lie_qwen_q8_planar_plan *,void *stream);
#endif
#if defined(LIE_QWEN_SSM_PANEL8_DIAGNOSTIC) && LIE_QWEN_SSM_PANEL8_DIAGNOSTIC
/* Diagnostic-only immutable panel; same enqueue/completion contract above. */
int lie_hip_qwen_ssm_panel_pack(const void *,size_t,void *,size_t,
    const lie_qwen_ssm_panel_plan *,void *stream);
int lie_hip_qwen_ssm_panel_apply(const lie_qwen_ssm_operand_io *,
    const lie_qwen_ssm_panel_plan *,void *stream);
#endif
#ifdef __cplusplus
}
#endif
#endif
