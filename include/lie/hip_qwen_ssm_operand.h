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
#ifdef __cplusplus
}
#endif
#endif
