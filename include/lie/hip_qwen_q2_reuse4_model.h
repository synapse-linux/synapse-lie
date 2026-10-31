/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_Q2_REUSE4_MODEL_H
#define LIE_HIP_QWEN_Q2_REUSE4_MODEL_H
#include "lie/qwen_routed.h"
#if !defined(LIE_QWEN_Q2_REUSE4_MODEL_DIAGNOSTIC) || !LIE_QWEN_Q2_REUSE4_MODEL_DIAGNOSTIC
#error "Reuse-aware Q2 model submission is private qualification only"
#endif
#ifdef __cplusplus
extern "C" {
#endif
/* Shared C17 phase/shape/binding owner for bench and server. Both comparison
 * arms force equal module residency. No allocation, wait or fallback retry
 * after an accepted submission. Unsupported phases/shapes use native. */
bool lie_qwen_q2_reuse4_model_submit(const lie_qwen_routed_request *,
    const lie_qwen_routed_bindings *, uint32_t rows, bool ordinary_prefill,
    bool candidate, void *stream);
bool lie_hip_qwen_q2_reuse4_resident(void);
/* The exact retained R659/R660 numerical entry; no new device implementation. */
bool lie_qualify_q2_reuse4(const lie_qwen_routed_request *,
                         const lie_qwen_routed_bindings *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
