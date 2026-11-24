/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_Q2_CODE_ADDRESS_H
#define LIE_HIP_QWEN_Q2_CODE_ADDRESS_H
#include "lie/qwen_routed.h"
#if !defined(LIE_QWEN_Q2_CODE_ADDRESS_DIAGNOSTIC) || !LIE_QWEN_Q2_CODE_ADDRESS_DIAGNOSTIC
#error "Q2 code-address entries are private qualification only"
#endif
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed original Q2 layout and stream. No allocation, wait or normal
 * selection. An enqueue error propagates without a second native enqueue. */
bool lie_hip_qwen_routed_q2_code_global32(const lie_qwen_routed_request *,
                                       const lie_qwen_routed_bindings *, void *);
bool lie_hip_qwen_routed_q2_code_buffer128(const lie_qwen_routed_request *,
                                        const lie_qwen_routed_bindings *, void *);
#if defined(LIE_QWEN_Q2_CODE_ADDRESS_MODEL_DIAGNOSTIC) && LIE_QWEN_Q2_CODE_ADDRESS_MODEL_DIAGNOSTIC
/* Force the same candidate module resident in both comparison arms. No launch,
 * allocation, synchronization or retained device/context state. */
bool lie_hip_qwen_q2_code_global32_resident(void);
#endif
#ifdef __cplusplus
}
#endif
#endif
