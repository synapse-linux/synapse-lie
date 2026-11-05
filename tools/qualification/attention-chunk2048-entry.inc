// SPDX-License-Identifier: MIT
// Same ten-argument ABI, original typed geometry and stream; no retry on error.
extern "C" int lie_diag_attention_chunk2048_submit(
        const lie_diag_attention_query_group_view *v, void *stream) {
    lie_diag_attention_query_group_plan p{};
    const int route = lie_diag_attention_chunk2048_plan_make(v, &p);
    if (route < 0) return -1;
    if (!route) return lie_diag_attention_qk_tagged_submit(v, stream);
    using namespace lie::qwen_hip::attention;
    const dim3 grid(p.native.launch.x, p.native.launch.y, p.native.launch.z);
    const auto ordered = static_cast<hipStream_t>(stream);
    const auto *k = static_cast<const __half*>(v->k);
    const auto *values = static_cast<const __half*>(v->v);
    if (p.native.late_v) {
        hipLaunchKernelGGL((WmmaTaggedChunk2048Kernel<4,kWmmaKeys,true,true>),
            grid,dim3(p.native.launch.threads),0,ordered,v->q,v->gate,k,values,
            v->mask,v->mask_words,v->out,v->start_pos,v->rows,p.native.first_query_group);
    } else {
        hipLaunchKernelGGL((WmmaTaggedChunk2048Kernel<4,kWmmaKeys,true,false>),
            grid,dim3(p.native.launch.threads),0,ordered,v->q,v->gate,k,values,
            v->mask,v->mask_words,v->out,v->start_pos,v->rows,p.native.first_query_group);
    }
    return hipGetLastError() == hipSuccess ? 0 : -3;
}
