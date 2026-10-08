/* SPDX-License-Identifier: MIT */
extern "C" lie_status lie_glm53_gpu_qwen_dense(lie_glm53_gpu *g,
    const lie_glm53_dense_plan *plan,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *input,const lie_glm53_dense_projection *group,
    uint32_t count,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
#if !LIE_GLM53_QWEN_MMQ
    (void)plan;(void)scratch;(void)input;(void)group;(void)count;
    return fail(e,LIE_UNSUPPORTED,"GLM Q8 dense candidate is not compiled");
#else
    lie_glm53_dense_plan p;
    if(!plan || !group || !count || count>2)
        return fail(e,LIE_INVALID,"Invalid Flash Q8 dense group");
    s=lie_glm53_dense_plan_make(plan->columns,plan->rows,plan->tokens,&p,e);
    if(s!=LIE_OK)return s;
    const lie_glm53_gpu_buffer *b[]={scratch,input,group[0].out,group[0].weights,
        count==2?group[1].out:nullptr,count==2?group[1].weights:nullptr};
    const size_t bytes[]={p.scratch_bytes,p.input_bytes,p.output_bytes,p.weight_bytes,
        p.output_bytes,p.weight_bytes};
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
    float *outputs[]={group[0].out->data,count==2?group[1].out->data:nullptr};
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_dense_launch(g->stream,&p,
        input->data,scratch->data,weights,outputs,count)),e);
    return s==LIE_OK?complete(g,e):s;
#endif
}
