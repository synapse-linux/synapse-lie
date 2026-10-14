/* SPDX-License-Identifier: MIT */
extern "C" lie_status lie_glm53_gpu_qwen_routed_projections(lie_glm53_gpu *g,
    const lie_glm53_routed_plan *plan,lie_glm53_gpu_buffer *gate_out,
    lie_glm53_gpu_buffer *up_out,lie_glm53_gpu_buffer *prepared,
    const lie_glm53_gpu_buffer *input,
    const lie_glm53_gpu_buffer *gate,const lie_glm53_gpu_buffer *up,
    const lie_glm53_gpu_routes_ticket *ticket,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
#if !LIE_GLM53_QWEN_MMQ
    (void)plan;(void)gate_out;(void)up_out;(void)prepared;(void)input;(void)gate;(void)up;(void)ticket;
    return fail(e,LIE_UNSUPPORTED,"GLM compact expert candidate is not compiled");
#else
    if(!plan)return fail(e,LIE_INVALID,"Missing Flash compact projection plan");
    lie_glm53_routed_plan p;
    s=lie_glm53_routed_plan_make(plan->tokens,plan->hidden,plan->ff,
        plan->experts,plan->slots,&p,e);if(s!=LIE_OK)return s;
    if(!g->submission_scope || !lie_glm53_routes_ticket_valid(g,ticket,
        g->routes_epoch,g->routes_buffer!=nullptr) || p.tokens!=g->routes_plan.tokens ||
        p.experts!=g->routes_plan.experts || p.slots!=g->routes_plan.slots)
        return fail(e,LIE_INVALID,"Stale Flash compact projection map");
    const lie_glm53_gpu_buffer *b[]={gate_out,up_out,prepared,input,gate,up};
    const size_t bytes[]={p.mid_bytes,p.mid_bytes,p.scratch_bytes,p.input_bytes,p.gate_bytes,p.gate_bytes};
    for(unsigned i=0;i<6;++i) {
        if(!has(g,b[i],bytes[i],i<3) ||
           (reinterpret_cast<uintptr_t>(b[i]->data)&(i==2 || i==3?15u:3u)) || overlaps(b[i],g->routes_buffer))
            return fail(e,LIE_INVALID,"Invalid Flash compact projection buffers");
        for(unsigned j=0;j<i;++j)if(j<3 && overlaps(b[i],b[j]))
            return fail(e,LIE_INVALID,"Aliased Flash compact projection buffers");
    }
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_routed_projections_launch(g->stream,&p,
        &g->routes_plan,g->routes_buffer->data,gate->data,up->data,input->data,
        prepared->data,gate_out->data,up_out->data)),e);
    return s==LIE_OK?complete(g,e):s;
#endif
}
extern "C" lie_status lie_glm53_gpu_qwen_routed(lie_glm53_gpu *g,
    const lie_glm53_routed_plan *plan,lie_glm53_gpu_buffer *out,
    lie_glm53_gpu_buffer *mid,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *input,const lie_glm53_gpu_buffer *gate,
    const lie_glm53_gpu_buffer *up,const lie_glm53_gpu_buffer *down,
    const lie_glm53_gpu_routes_ticket *ticket,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
#if !LIE_GLM53_QWEN_MMQ
    (void)plan;(void)out;(void)mid;(void)scratch;(void)input;
    (void)gate;(void)up;(void)down;(void)ticket;
    return fail(e,LIE_UNSUPPORTED,"GLM compact expert candidate is not compiled");
#else
    if(!plan)return fail(e,LIE_INVALID,"Missing Flash compact expert plan");
    lie_glm53_routed_plan p;
    s=lie_glm53_routed_plan_make(plan->tokens,plan->hidden,plan->ff,
        plan->experts,plan->slots,&p,e);if(s!=LIE_OK)return s;
    if(!g->submission_scope || !lie_glm53_routes_ticket_valid(g,ticket,
        g->routes_epoch,g->routes_buffer!=nullptr) || p.tokens!=g->routes_plan.tokens ||
        p.experts!=g->routes_plan.experts || p.slots!=g->routes_plan.slots)
        return fail(e,LIE_INVALID,"Stale or incompatible Flash compact expert map");
    const lie_glm53_gpu_buffer *b[]={out,mid,scratch,input,gate,up,down};
    /* Keep the full F32 output reservation validated even if the opt-in
     * routed producer writes a logical F16 prefix for its next consumer. */
    const size_t bytes[]={p.output_bytes,p.mid_bytes,p.scratch_bytes,p.input_bytes,
        p.gate_bytes,p.gate_bytes,p.down_bytes};
    for(unsigned i=0;i<7;++i) {
        const uintptr_t alignment=(i==2 || i==3)?15u:3u;
        if(!has(g,b[i],bytes[i],i<3) ||
           (reinterpret_cast<uintptr_t>(b[i]->data)&alignment) ||
           overlaps(b[i],g->routes_buffer))
            return fail(e,LIE_INVALID,"Invalid Flash compact expert buffers");
        for(unsigned j=0;j<i;++j)if(j<3 && overlaps(b[i],b[j]))
            return fail(e,LIE_INVALID,"Aliased Flash compact expert buffers");
    }
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_routed_launch(g->stream,&p,
        &g->routes_plan,g->routes_buffer->data,gate->data,up->data,down->data,
        input->data,scratch->data,mid->data,out->data)),e);
    return s==LIE_OK?complete(g,e):s;
#endif
}
