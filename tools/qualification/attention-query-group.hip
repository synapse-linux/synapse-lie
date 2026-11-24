// SPDX-License-Identifier: MIT
// Private port of the shared Gufo-derived attention body. No new precision
// reduction: native F32 Q/softmax/accumulation and original F16 fragments/KV.
#include "attention-query-group.h"
#include "lie/hip_qwen_attention.h"
#include "qwen_flash/attention_wmma.hpp"

extern "C" int lie_diag_attention_query_group_submit(
        const lie_diag_attention_query_group_view *v,uint32_t width,void *stream) {
    lie_diag_attention_query_group_plan p{};
    if(!lie_diag_attention_query_group_plan_make(v,width,&p))return -1;
    if(width==4) {
        return lie_hip_qwen_attention_wmma(v->q,v->gate,v->k,v->v,v->mask,v->mask_words,
            v->out,v->rows,v->start_pos,24,2,256,4,stream,v->last_only,nullptr)?0:-1;
    }
    using namespace lie::qwen_hip::attention;
    const dim3 grid(p.native.launch.x,p.native.launch.y,p.native.launch.z);
    const auto ordered=static_cast<hipStream_t>(stream);
    const auto *k=static_cast<const __half*>(v->k),*values=static_cast<const __half*>(v->v);
    if(p.native.late_v) {
        hipLaunchKernelGGL((WmmaCausalAttentionKernel<1,kWmmaKeys,true,true>),grid,
            dim3(p.native.launch.threads),0,ordered,v->q,v->gate,k,values,v->mask,
            v->mask_words,v->out,v->start_pos,v->rows,p.native.first_query_group);
    } else {
        hipLaunchKernelGGL((WmmaCausalAttentionKernel<1,kWmmaKeys,true,false>),grid,
            dim3(p.native.launch.threads),0,ordered,v->q,v->gate,k,values,v->mask,
            v->mask_words,v->out,v->start_pos,v->rows,p.native.first_query_group);
    }
    return 0;
}
