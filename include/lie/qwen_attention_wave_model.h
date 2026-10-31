/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_ATTENTION_WAVE_MODEL_H
#define LIE_QWEN_ATTENTION_WAVE_MODEL_H
#include "lie/qwen_attention_view.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    uint32_t rows,start_pos,heads,kv_heads,head_dim,ratio,mask_words;
    uint32_t scratch_rows,context_capacity;
    bool sparse,last_only,ordinary_prefill;
} lie_qwen_attention_wave_model_request;
/* Eligibility only: existing late-V regime,ordinary2048-row prefill and the
 * measured short mask workspace. Flag OFF still enters the matched native
 * control. Decode,MTP,draft,batch,vision and unmeasured shapes remain native. */
bool lie_qwen_attention_wave_model_eligible(const lie_qwen_attention_wave_model_request*);
#ifdef __cplusplus
}
#endif
#endif
