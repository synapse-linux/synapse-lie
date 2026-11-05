/* SPDX-License-Identifier: MIT */
#ifndef LIE_ATTENTION_CHUNK2048_MODEL_H
#define LIE_ATTENTION_CHUNK2048_MODEL_H
#if !LIE_QWEN_ATTENTION_CHUNK2048_MODEL_SCREEN
#error "Complete-chunk model comparison is private and requires its qualified build"
#endif
#include "lie/hip_qwen_attention_tagged_model.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Explicit ordinary-prefill semantics come from the shared request owner.
 * Both arms check both exact modules; any accepted error is terminal. */
bool lie_qwen_attention_chunk2048_model_submit(
    const lie_qwen_attention_model_request*,const lie_qwen_attention_view*,bool,void*);
bool lie_hip_qwen_attention_chunk2048_resident(bool late);
extern const void *const lie_attn_chunk2048_early_handle;
extern const void *const lie_attn_chunk2048_late_handle;
#ifdef __cplusplus
}
#endif
#endif
