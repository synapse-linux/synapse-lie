/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_ATTENTION_WAVE_MODEL_H
#define LIE_HIP_QWEN_ATTENTION_WAVE_MODEL_H
#include "lie/qwen_attention_wave_model.h"
#if !defined(LIE_QWEN_ATTENTION_WAVE_STAGING_MODEL_DIAGNOSTIC) || !LIE_QWEN_ATTENTION_WAVE_STAGING_MODEL_DIAGNOSTIC
#error "Wave-owned attention model entry is private qualification only"
#endif
#ifdef __cplusplus
extern "C" {
#endif
/* Both arms validate the same loans and force the exact qualified candidate
 * module resident before selecting an enqueue. No allocation,synchronization,
 * retained context or native retry after an accepted failure. */
bool lie_qwen_attention_wave_model_submit(const lie_qwen_attention_wave_model_request*,
    const lie_qwen_attention_view*,bool candidate,void *stream);
bool lie_hip_qwen_attention_wave_staging_resident(void);
/* Retained R639 host-entry ABI; implementation and full device image are reused
 * unchanged. The legacy name is internal to this private qualification path. */
int lie_diag_attention_wave_staging_submit(const lie_qwen_attention_view*,void *stream);
#ifdef __cplusplus
}
#endif
#endif
