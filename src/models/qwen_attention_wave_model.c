/* SPDX-License-Identifier: MIT */
#include "lie/qwen_attention_wave_model.h"
bool lie_qwen_attention_wave_model_eligible(const lie_qwen_attention_wave_model_request *r) {
    lie_qwen_attention_plan plan;
    return lie_qwen_attention_model_prefill_plan(r,&plan)&&plan.late_v;
}
