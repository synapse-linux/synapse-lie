/* SPDX-License-Identifier: MIT */
static lie_status qwen_matvecs(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *x,uint32_t k,
    const lie_glm53_qwen_projection *p,uint32_t count,bool decode,lie_error *e) {
    (void)decode;
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!p || !count || count>16 || !k || k>16384 || (k%256 && k!=128))
        return fail(e,LIE_INVALID,"Invalid Qwen GLM projection geometry");
    size_t packed_bytes=static_cast<size_t>(k/32)*36;
    if(!has(g,scratch,packed_bytes+4,true) || !has(g,x,static_cast<size_t>(k)*4) ||
       overlaps(scratch,x) || overlaps(scratch,g->routes_buffer) ||
       overlaps(x,g->routes_buffer) || (reinterpret_cast<uintptr_t>(scratch->data)&3) ||
       (reinterpret_cast<uintptr_t>(x->data)&3))
        return fail(e,LIE_INVALID,"Invalid Qwen GLM projection buffers");
    for(uint32_t i=0;i<count;++i) {
        const auto &d=p[i];
        if(d.type!=8 && d.type!=10 && d.type!=12 && d.type!=16)
            return fail(e,LIE_UNSUPPORTED,"Unsupported Qwen GLM projection format");
        if((k%256 && d.type!=8) || !d.rows || d.rows>154880 ||
           !d.banks || d.banks>288 || d.bank>=d.banks ||
           (d.rows_per_wave!=1 && d.rows_per_wave!=4))
            return fail(e,LIE_INVALID,"Invalid Qwen GLM projection geometry");
        if(!has(g,d.out,static_cast<size_t>(d.rows)*4,true) ||
           !has(g,d.weights,row_bytes(d.type,k)*d.rows*d.banks) ||
           overlaps(d.out,scratch) || overlaps(d.out,x) ||
           overlaps(scratch,d.weights) || overlaps(d.out,g->routes_buffer) ||
           overlaps(d.weights,g->routes_buffer) ||
           (reinterpret_cast<uintptr_t>(d.out->data)&3) ||
           (reinterpret_cast<uintptr_t>(d.weights->data)&3))
            return fail(e,LIE_INVALID,"Invalid Qwen GLM projection buffers");
    }
    /* Cross-descriptor aliases matter too: a prior output must never overwrite
     * a later weight/input. Validate the whole group before packing input. */
    for(uint32_t i=0;i<count;++i)for(uint32_t j=0;j<count;++j) {
        if(overlaps(p[i].out,p[j].weights) || (i!=j && overlaps(p[i].out,p[j].out)))
            return fail(e,LIE_INVALID,"Aliased Qwen GLM projection group");
    }
    auto *ids=reinterpret_cast<int32_t *>(reinterpret_cast<char *>(scratch->data)+packed_bytes);
    s=checked(g,hipMemsetAsync(ids,0,4,g->stream),e);if(s!=LIE_OK)return s;
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_pack_launch(g->stream,
        x->data,scratch->data,k)),e);if(s!=LIE_OK)return s;
    for(uint32_t i=0;i<count;++i) {
        const auto &d=p[i];
        const unsigned char *weight=reinterpret_cast<const unsigned char *>(d.weights->data)+
            row_bytes(d.type,k)*d.rows*d.bank;
#if LIE_GLM53_Q8_DECODE_PIPELINE
        if(decode && d.type==8 && d.rows_per_wave==1 && d.rows>=2048 &&
           (k==2048 || k==4096 || k==8192 || k==16384)) {
            s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_q8_pipeline_launch(
                g->stream,weight,scratch->data,d.out->data,k,d.rows)),e);
            if(s!=LIE_OK)return s;
            continue;
        }
#endif
        s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_project_launch(g->stream,
            weight,scratch->data,ids,d.out->data,d.type,k,d.rows,d.rows_per_wave)),e);
        if(s!=LIE_OK)return s;
    }
    return complete(g,e);
}
extern "C" lie_status lie_glm53_gpu_qwen_matvecs(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *x,uint32_t k,
    const lie_glm53_qwen_projection *p,uint32_t count,lie_error *e) {
    return qwen_matvecs(g,scratch,x,k,p,count,false,e);
}
extern "C" lie_status lie_glm53_gpu_qwen_matvecs_decode(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *x,uint32_t k,
    const lie_glm53_qwen_projection *p,uint32_t count,lie_error *e) {
    return qwen_matvecs(g,scratch,x,k,p,count,true,e);
}
extern "C" lie_status lie_glm53_gpu_qwen_matvec(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t k,uint32_t m,
    uint32_t banks,uint32_t bank,const lie_glm53_gpu_buffer *x,
    uint32_t row_group,lie_error *e) {
    const lie_glm53_qwen_projection p={out,w,type,m,banks,bank,row_group};
    return lie_glm53_gpu_qwen_matvecs(g,scratch,x,k,&p,1,e);
}
