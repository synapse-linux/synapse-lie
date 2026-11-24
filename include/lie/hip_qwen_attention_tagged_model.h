/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_ATTENTION_TAGGED_MODEL_H
#define LIE_HIP_QWEN_ATTENTION_TAGGED_MODEL_H
#include "lie/qwen_attention_model.h"
#if !LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DEFAULT && !LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC
#error "Compact-tag model submission requires an admitted build mode"
#endif
#if LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DEFAULT && LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC
#error "Compact-tag automatic and diagnostic build modes are exclusive"
#endif
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qwen_attention_tagged_model_eligible(const lie_qwen_attention_model_request*);
bool lie_qwen_attention_tagged_model_submit(const lie_qwen_attention_model_request*,const lie_qwen_attention_view*,bool,void*);
/* Normal callers cannot turn an admitted operation into a diagnostic arm.
 * Both modes share the same span/phase/residency and sticky-error owner. */
bool lie_qwen_attention_tagged_model_submit_automatic(const lie_qwen_attention_model_request*,const lie_qwen_attention_view*,void*);
bool lie_hip_qwen_attention_tagged_resident(bool late);
int lie_diag_attention_qk_tagged_submit(const lie_qwen_attention_view*,void*);
/* The aliases denote compiler-generated handle OBJECTS. HIP uses their
 * addresses; their stored values are different launch-stub pointers. */
extern const void *const lie_attn_qk_tagged_early_handle;
extern const void *const lie_attn_qk_tagged_late_handle;
#ifdef __cplusplus
}
#endif
#endif
