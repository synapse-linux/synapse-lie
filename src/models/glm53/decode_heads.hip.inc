/* SPDX-License-Identifier: MIT */
/* Head addressing/ownership only; the selected Qwen numerical bodies are
 * unchanged. This candidate requires separate GLM numerical/quality gates. */
__global__ static void decode_head_ids(int32_t *ids) {
    unsigned head=threadIdx.x;
    if(head<64)ids[head]=static_cast<int32_t>(head);
}
extern "C" lie_status lie_glm53_gpu_qwen_decode_heads(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *weights,const lie_glm53_gpu_buffer *input,
    uint32_t k,uint32_t m,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!g->submission_scope || g->routes_buffer ||
       !((k==256 && m==512) || (k==512 && m==256)))
        return fail(e,LIE_INVALID,"Invalid scoped Flash decode head projection");
    const size_t packed_bytes=64u*static_cast<size_t>(k/32)*36u;
    const lie_glm53_gpu_buffer *all[]={out,scratch,weights,input};
    const size_t bytes[]={64u*static_cast<size_t>(m)*4u,packed_bytes+64u*4u,
        row_bytes(8,k)*m*64u,64u*static_cast<size_t>(k)*4u};
    /* Complete validation before IDs, packed activations or output mutate. */
    for(unsigned i=0;i<4;++i) {
        if(!has(g,all[i],bytes[i],i<2) ||
           (reinterpret_cast<uintptr_t>(all[i]->data)&3u))
            return fail(e,LIE_INVALID,"Invalid or unaligned Flash decode head buffer");
        for(unsigned j=0;j<i;++j)if((i<2 || j<2) && overlaps(all[i],all[j]))
            return fail(e,LIE_INVALID,"Aliased Flash decode head projection");
    }
    auto *ids=reinterpret_cast<int32_t *>(reinterpret_cast<char *>(scratch->data)+packed_bytes);
    hipLaunchKernelGGL(decode_head_ids,dim3(1),dim3(64),0,g->stream,ids);
    s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_pack_decode_heads_launch(
        g->stream,input->data,scratch->data,k)),e);if(s!=LIE_OK)return s;
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_decode_heads_launch(
        g->stream,weights->data,scratch->data,ids,out->data,k,m)),e);
    return s==LIE_OK?complete(g,e):s;
}
