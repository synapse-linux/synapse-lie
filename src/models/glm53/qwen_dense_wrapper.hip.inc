/* SPDX-License-Identifier: MIT */
static lie_status qwen_dense_checked(lie_glm53_gpu *g,
    const lie_glm53_dense_plan *plan,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *input,const lie_glm53_dense_projection *group,
    uint32_t count,bool half,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
#if !LIE_GLM53_QWEN_MMQ
    (void)plan;(void)scratch;(void)input;(void)group;(void)count;(void)half;
    return fail(e,LIE_UNSUPPORTED,"GLM Q8 dense candidate is not compiled");
#else
    lie_glm53_dense_plan p;
    if(!plan || !group || !count || count>2)
        return fail(e,LIE_INVALID,"Invalid Flash Q8 dense group");
    s=lie_glm53_dense_plan_make(plan->columns,plan->rows,plan->tokens,&p,e);
    if(s!=LIE_OK)return s;
    if(half && (p.columns!=4096 || p.rows!=8192 || p.tokens<512 ||
                p.mode!=LIE_GLM53_DENSE_I8_BK4))
        return fail(e,LIE_INVALID,"Invalid Flash KDA half projection");
    const lie_glm53_gpu_buffer *b[]={scratch,input,group[0].out,group[0].weights,
        count==2?group[1].out:nullptr,count==2?group[1].weights:nullptr};
    const size_t output_bytes=half?p.output_bytes/2:p.output_bytes;
    const size_t bytes[]={p.scratch_bytes,p.input_bytes,output_bytes,p.weight_bytes,
        output_bytes,p.weight_bytes};
    const bool writable[]={true,false,true,false,true,false};
    for(uint32_t i=0;i<2+2*count;++i) {
        if(!has(g,b[i],bytes[i],writable[i]) ||
           (reinterpret_cast<uintptr_t>(b[i]->data)&(i==3 || i==5?1u:15u)) ||
           overlaps(b[i],g->routes_buffer))
            return fail(e,LIE_INVALID,"Invalid Flash Q8 dense buffers");
        for(uint32_t j=0;j<i;++j)if((writable[i] || writable[j]) && overlaps(b[i],b[j]))
            return fail(e,LIE_INVALID,"Aliased Flash Q8 dense group");
    }
    const void *weights[]={group[0].weights->data,count==2?group[1].weights->data:nullptr};
    if(half) {
        void *outputs[]={group[0].out->data,count==2?group[1].out->data:nullptr};
        s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_dense_kda_half(g->stream,&p,
            input->data,scratch->data,weights,outputs,count)),e);
    } else {
        float *outputs[]={group[0].out->data,count==2?group[1].out->data:nullptr};
        s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_dense_launch(g->stream,&p,
            input->data,scratch->data,weights,outputs,count)),e);
    }
    return s==LIE_OK?complete(g,e):s;
#endif
}
extern "C" lie_status lie_glm53_gpu_qwen_dense(lie_glm53_gpu *g,
    const lie_glm53_dense_plan *plan,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *input,const lie_glm53_dense_projection *group,
    uint32_t count,lie_error *e) {
    return qwen_dense_checked(g,plan,scratch,input,group,count,false,e);
}
extern "C" lie_status lie_glm53_gpu_qwen_dense_kda_half(lie_glm53_gpu *g,
    const lie_glm53_dense_plan *plan,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *input,const lie_glm53_dense_projection *group,
    uint32_t count,lie_error *e) {
    return qwen_dense_checked(g,plan,scratch,input,group,count,true,e);
}
extern "C" lie_status lie_glm53_gpu_qwen_dense_prepared(lie_glm53_gpu *g,
    const lie_glm53_dense_plan *plan,const lie_glm53_gpu_buffer *packed,
    const lie_glm53_dense_projection *projection,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
#if !LIE_GLM53_QWEN_MMQ
    (void)plan;(void)packed;(void)projection;
    return fail(e,LIE_UNSUPPORTED,"GLM Q8 dense candidate is not compiled");
#else
    lie_glm53_dense_plan p;
    if(!plan || !projection)return fail(e,LIE_INVALID,"Invalid prepared Flash Q8 projection");
    s=lie_glm53_dense_plan_make(plan->columns,plan->rows,plan->tokens,&p,e);
    if(s!=LIE_OK)return s;
    if(p.mode==LIE_GLM53_DENSE_F16 || !has(g,packed,p.scratch_bytes) ||
       !has(g,projection->out,p.output_bytes,true) ||
       !has(g,projection->weights,p.weight_bytes) ||
       (reinterpret_cast<uintptr_t>(packed->data)&255) ||
       (reinterpret_cast<uintptr_t>(projection->out->data)&15) ||
       (reinterpret_cast<uintptr_t>(projection->weights->data)&1) ||
       overlaps(packed,projection->out) || overlaps(packed,projection->weights) ||
       overlaps(projection->out,projection->weights) ||
       overlaps(packed,g->routes_buffer) ||
       overlaps(projection->out,g->routes_buffer) ||
       overlaps(projection->weights,g->routes_buffer))
        return fail(e,LIE_INVALID,"Invalid prepared Flash Q8 buffers");
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_dense_project_prepared(
        g->stream,&p,packed->data,projection->weights->data,projection->out->data)),e);
    return s==LIE_OK?complete(g,e):s;
#endif
}
