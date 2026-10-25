/* SPDX-License-Identifier: MIT */
/* Private publication policy; original HC contracts remain in qwen_hc.c. */
#include "lie/qwen_hc.h"
bool lie_qwen_hc_down_half_only_eligible(const lie_qwen_hc_projection_request *r,
 bool ordinary_prefill,lie_qwen_hc_epilogue_kind consumer,
 bool activated_f32_observed) {
 return !activated_f32_observed&&
   lie_qwen_hc_down_chain_eligible(r,ordinary_prefill)&&
   (consumer==LIE_QWEN_HC_EPILOGUE_RAW_Q8||
    consumer==LIE_QWEN_HC_EPILOGUE_RAW_F16||
    consumer==LIE_QWEN_HC_EPILOGUE_DEFERRED);
}

bool lie_qwen_hc_half_only_model_eligible(
 const lie_qwen_hc_projection_request *r,lie_qwen_hc_epilogue_kind consumer,
 const lie_qwen_hc_half_only_scope *s) {
 /* A predeclared private 2K..8K model screen, not a measured winning interval. */
 if(!r||!s||!s->prefill||s->mtp||s->speculative||s->batched||s->vision||
    s->steering||s->observed||s->rows!=r->rows||s->rows!=2048||
    !s->capacity||s->prefix>s->capacity||s->rows>s->capacity-s->prefix)
   return false;
 const uint32_t frontier=s->prefix+s->rows;
 return frontier>=2048&&frontier<=8192&&
   lie_qwen_hc_down_half_only_eligible(r,true,consumer,false);
}
