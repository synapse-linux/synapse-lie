/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_ATTENTION_MODEL_H
#define LIE_QWEN_ATTENTION_MODEL_H
#include "lie/qwen_attention_view.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Shared qualification envelope; it does not execute attention or select a
 * numerical variant. Ordinary sparse PP2048 only; other regimes remain native. */
typedef struct {
    uint32_t rows,start_pos,heads,kv_heads,head_dim,ratio,mask_words;
    uint32_t scratch_rows,context_capacity;
    bool sparse,last_only,ordinary_prefill;
} lie_qwen_attention_model_request;
bool lie_qwen_attention_model_prefill_plan(const lie_qwen_attention_model_request*,lie_qwen_attention_plan*);
bool lie_qwen_attention_model_view_plan(const lie_qwen_attention_model_request*,const lie_qwen_attention_view*,lie_qwen_attention_view_plan*);
#ifdef __cplusplus
}
#endif
#endif
