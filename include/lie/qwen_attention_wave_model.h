/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_ATTENTION_WAVE_MODEL_H
#define LIE_QWEN_ATTENTION_WAVE_MODEL_H
#include "lie/qwen_attention_model.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef lie_qwen_attention_model_request lie_qwen_attention_wave_model_request;
/* Eligibility only: existing late-V regime,ordinary2048-row prefill and the
 * measured short mask workspace. Flag OFF still enters the matched native
 * control. Decode,MTP,draft,batch,vision and unmeasured shapes remain native. */
bool lie_qwen_attention_wave_model_eligible(const lie_qwen_attention_wave_model_request*);
#ifdef __cplusplus
}
#endif
#endif
