/* SPDX-License-Identifier: MIT */
/* Original selected MMVQ arithmetic, no host route transfer or expert loop. */
__global__ static void decode_safe_routes(int32_t *safe,uint32_t *fault,
    const int32_t *ids,const float *weights) {
    unsigned slot=threadIdx.x;
    if(slot<8) {
        int32_t id=ids[slot];
        bool valid=id>=0 && id<288 && isfinite(weights[slot]);
        safe[slot]=valid?id:-1;
        if(!valid)atomicOr(fault,1u);
    }
}
extern "C" lie_status lie_glm53_gpu_qwen_decode_experts(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *shared,const lie_glm53_gpu_buffer *input,
    const lie_glm53_gpu_buffer *ids,const lie_glm53_gpu_buffer *route_weights,
    const lie_glm53_gpu_buffer *const weights[3],lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!b || !weights || !g->submission_scope || g->routes_buffer)
        return fail(e,LIE_INVALID,"Invalid scoped Flash decode expert group");
    const lie_glm53_gpu_buffer *all[]={out,b[GB_SCRATCH],b[GB_MAPS],b[GB_FAULT],
        b[GB_FF_GATE],b[GB_FF_UP],b[GB_FF_MID],b[GB_EXPERT],input,shared,
        ids,route_weights,weights[0],weights[1],weights[2]};
    const size_t bytes[]={16384,18432,32,4,65536,65536,65536,131072,
        16384,16384,32,32,row_bytes(16,4096)*2048*288,
        row_bytes(16,4096)*2048*288,row_bytes(10,2048)*4096*288};
    /* Every late weight/input/alias is checked before safe IDs or fault mutate. */
    for(unsigned i=0;i<15;++i) {
        if(!has(g,all[i],bytes[i],i<8) ||
           (reinterpret_cast<uintptr_t>(all[i]->data)&3))
            return fail(e,LIE_INVALID,"Invalid or unaligned Flash decode expert buffer");
        for(unsigned j=0;j<i;++j)if((i<8 || j<8) && overlaps(all[i],all[j]))
            return fail(e,LIE_INVALID,"Aliased Flash decode expert group");
    }
    auto *safe=reinterpret_cast<int32_t *>(b[GB_MAPS]->data);
    hipLaunchKernelGGL(decode_safe_routes,dim3(1),dim3(32),0,g->stream,
        safe,reinterpret_cast<uint32_t *>(b[GB_FAULT]->data),
        reinterpret_cast<const int32_t *>(ids->data),route_weights->data);
    s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_pack_launch(g->stream,
        input->data,b[GB_SCRATCH]->data,4096)),e);if(s!=LIE_OK)return s;
    for(unsigned i=0;i<2;++i) {
        s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_decode_experts_launch(
            g->stream,weights[i]->data,b[GB_SCRATCH]->data,safe,
            b[i?GB_FF_UP:GB_FF_GATE]->data,0)),e);if(s!=LIE_OK)return s;
    }
    hipLaunchKernelGGL(swiglu_vector,dim3(64),dim3(256),0,g->stream,
        b[GB_FF_MID]->data,b[GB_FF_GATE]->data,b[GB_FF_UP]->data,16384,10.0f);
    s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
    /* FIFO makes both shared-input consumers retire before scratch replacement. */
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_pack_decode_down_launch(
        g->stream,b[GB_FF_MID]->data,b[GB_SCRATCH]->data)),e);if(s!=LIE_OK)return s;
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_decode_experts_launch(
        g->stream,weights[2]->data,b[GB_SCRATCH]->data,safe,b[GB_EXPERT]->data,1)),e);
    if(s!=LIE_OK)return s;
    hipLaunchKernelGGL(experts_combine,dim3(16),dim3(256),0,g->stream,
        out->data,b[GB_EXPERT]->data,route_weights->data,shared->data);
    return complete(g,e);
}
