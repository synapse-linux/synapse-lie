/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_ATTENTION_TAGGED_MODEL_H
#define LIE_HIP_QWEN_ATTENTION_TAGGED_MODEL_H
#include "lie/qwen_attention_model.h"
#if !defined(LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC) || !LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC
#error "Compact-tag model submission is private qualification only"
#endif
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qwen_attention_tagged_model_eligible(const lie_qwen_attention_model_request*);
bool lie_qwen_attention_tagged_model_submit(const lie_qwen_attention_model_request*,const lie_qwen_attention_view*,bool,void*);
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
