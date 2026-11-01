// SPDX-License-Identifier: MIT
// Exact borrowed entry shared by HIP and the CPU launch recorder.
extern "C" int lie_diag_attention_qk_prune_submit(
        const lie_diag_attention_query_group_view *v,void *stream) {
    lie_diag_attention_query_group_plan p{};
    if(!lie_diag_attention_query_group_plan_make(v,4,&p))return -1;
    using namespace lie::qwen_hip::attention;
    const dim3 grid(p.native.launch.x,p.native.launch.y,p.native.launch.z);
    const auto ordered=static_cast<hipStream_t>(stream);
    const auto *k=static_cast<const __half*>(v->k);
    const auto *values=static_cast<const __half*>(v->v);
    if(p.native.late_v) {
        hipLaunchKernelGGL((WmmaQkPrunedAttentionKernel<4,kWmmaKeys,true,true>),
            grid,dim3(p.native.launch.threads),0,ordered,v->q,v->gate,k,values,
            v->mask,v->mask_words,v->out,v->start_pos,v->rows,p.native.first_query_group);
    } else {
        hipLaunchKernelGGL((WmmaQkPrunedAttentionKernel<4,kWmmaKeys,true,false>),
            grid,dim3(p.native.launch.threads),0,ordered,v->q,v->gate,k,values,
            v->mask,v->mask_words,v->out,v->start_pos,v->rows,p.native.first_query_group);
    }
    return hipGetLastError()==hipSuccess?0:-3;
}
