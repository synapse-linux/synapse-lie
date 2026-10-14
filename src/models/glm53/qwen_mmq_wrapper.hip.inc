/* SPDX-License-Identifier: MIT */
extern "C" lie_status lie_glm53_gpu_qwen_heads(lie_glm53_gpu *g,
    const lie_glm53_mmq_heads_plan *plan,lie_glm53_gpu_buffer *out,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *weights,
    const lie_glm53_gpu_buffer *input,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
#if !LIE_GLM53_QWEN_MMQ
    (void)plan;(void)out;(void)scratch;(void)weights;(void)input;
    return fail(e,LIE_UNSUPPORTED,"GLM Qwen matrix candidate is not compiled");
#else
    if(!plan)return fail(e,LIE_INVALID,"Missing Flash per-head matrix plan");
    lie_glm53_mmq_heads_plan p;
    s=lie_glm53_mmq_heads_make(plan->type,plan->columns,plan->rows,plan->heads,
        plan->tokens,plan->tile_columns,&p,e);if(s!=LIE_OK)return s;
    if(!has(g,out,p.output_bytes,true) || !has(g,scratch,p.scratch_bytes,true) ||
       !has(g,weights,p.weight_bytes) || !has(g,input,p.input_bytes) ||
       (reinterpret_cast<uintptr_t>(out->data)&3) ||
       (reinterpret_cast<uintptr_t>(scratch->data)&15) ||
       (reinterpret_cast<uintptr_t>(input->data)&15) ||
       (reinterpret_cast<uintptr_t>(weights->data)&3) ||
       overlaps(out,scratch) || overlaps(out,weights) || overlaps(out,input) ||
       overlaps(scratch,weights) || overlaps(scratch,input) ||
       overlaps(out,g->routes_buffer) || overlaps(scratch,g->routes_buffer) ||
       overlaps(input,g->routes_buffer) || overlaps(weights,g->routes_buffer))
        return fail(e,LIE_INVALID,"Invalid Flash per-head matrix buffers");
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_mmq_heads_launch(g->stream,&p,
        weights->data,input->data,scratch->data,out->data)),e);
    return s==LIE_OK?complete(g,e):s;
#endif
}
extern "C" lie_status lie_glm53_gpu_routes_begin(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *maps,const lie_glm53_gpu_buffer *ids,
    uint32_t tokens,uint32_t experts,uint32_t slots,
    lie_glm53_gpu_routes_ticket *ticket,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
#if !LIE_GLM53_QWEN_MMQ
    (void)maps;(void)ids;(void)tokens;(void)experts;(void)slots;(void)ticket;
    return fail(e,LIE_UNSUPPORTED,"GLM Qwen matrix candidate is not compiled");
#else
    if(!ticket || !g->submission_scope || g->routes_buffer || g->routes_epoch==UINT64_MAX)
        return fail(e,LIE_INVALID,"Invalid GLM expert map lifetime");
    lie_glm53_mmq_routes r;
    s=lie_glm53_mmq_routes_make(tokens,experts,slots,&r,e);if(s!=LIE_OK)return s;
    if(!has(g,maps,r.bytes,true) || !has(g,ids,r.assignments*4ull) ||
       overlaps(maps,ids) || (reinterpret_cast<uintptr_t>(maps->data)&15) ||
       (reinterpret_cast<uintptr_t>(ids->data)&3))
        return fail(e,LIE_INVALID,"Invalid GLM expert map buffers");
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_mmq_routes_launch(g->stream,&r,
        reinterpret_cast<const int32_t *>(ids->data),maps->data)),e);
    if(s!=LIE_OK)return s;
    ++g->routes_epoch;g->routes_plan=r;g->routes_buffer=maps;
    *ticket={g,g->routes_epoch};return LIE_OK;
#endif
}
extern "C" lie_status lie_glm53_gpu_routes_end(lie_glm53_gpu *g,
    const lie_glm53_gpu_routes_ticket *ticket,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!g->submission_scope || !lie_glm53_routes_ticket_valid(g,ticket,
        g->routes_epoch,g->routes_buffer!=nullptr))
        return fail(e,LIE_INVALID,"Stale GLM expert map ticket");
    /* All consumers have been admitted in FIFO order. The next preparation
     * may overwrite maps only after those consumers; scope_end/close drain. */
    g->routes_buffer=nullptr;return LIE_OK;
}
static lie_status qwen_mmq_group_checked(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *input,
    const lie_glm53_mmq_projection *projection,uint32_t count,
    const lie_glm53_gpu_routes_ticket *ticket,bool half_output,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
#if !LIE_GLM53_QWEN_MMQ
    (void)scratch;(void)input;(void)projection;(void)count;(void)ticket;(void)half_output;
    return fail(e,LIE_UNSUPPORTED,"GLM Qwen matrix candidate is not compiled");
#else
    if(!projection || !count || count>LIE_GLM53_MMQ_MAX_PROJECTIONS)
        return fail(e,LIE_INVALID,"Invalid GLM matrix projection group");
    lie_glm53_mmq_plan plans[LIE_GLM53_MMQ_MAX_PROJECTIONS];
    for(uint32_t i=0;i<count;++i)plans[i]=projection[i].plan;
    lie_glm53_mmq_group group;
    s=lie_glm53_mmq_group_make(plans,count,&group,e);if(s!=LIE_OK)return s;
    if(half_output) {
        if(ticket || count!=2)
            return fail(e,LIE_INVALID,"Invalid half KDA Q/K group");
        for(uint32_t i=0;i<count;++i) {
            const auto &p=group.plan[i];
            if(p.type!=12 || p.columns!=4096 || p.rows!=8192 ||
               p.tokens<512 || p.experts!=1 || p.slots!=1 || p.unique_inputs)
                return fail(e,LIE_INVALID,"Invalid half KDA Q/K plan");
        }
    }
    const lie_glm53_mmq_routes *routes=nullptr;
    const lie_glm53_gpu_buffer *maps=nullptr;
    if(group.plan[0].experts>1) {
        if(!g->submission_scope || !lie_glm53_routes_ticket_valid(g,ticket,
            g->routes_epoch,g->routes_buffer!=nullptr) || group.plan[0].tokens!=g->routes_plan.tokens ||
           group.plan[0].experts!=g->routes_plan.experts || group.plan[0].slots!=g->routes_plan.slots)
            return fail(e,LIE_INVALID,"Stale or incompatible GLM matrix expert map");
        routes=&g->routes_plan;maps=g->routes_buffer;
    }else if(ticket)return fail(e,LIE_INVALID,"Unexpected dense GLM matrix map ticket");
    if(!has(g,scratch,group.scratch_bytes,true) ||
       !has(g,input,group.plan[0].input_bytes) || overlaps(scratch,input) ||
       overlaps(scratch,g->routes_buffer) || overlaps(input,g->routes_buffer) ||
       (reinterpret_cast<uintptr_t>(scratch->data)&15) ||
       (reinterpret_cast<uintptr_t>(input->data)&15))
        return fail(e,LIE_INVALID,"Invalid GLM prepared matrix input");
    /* Validate the complete group, including cross-projection weight/output
     * aliases and active maps, before the first packing or launch. */
    for(uint32_t i=0;i<count;++i) {
        const auto &d=projection[i];const auto &p=group.plan[i];
        if(!has(g,d.out,half_output?p.output_bytes/2:p.output_bytes,true) ||
           !has(g,d.weights,p.weight_bytes) ||
           (reinterpret_cast<uintptr_t>(d.out->data)&3) ||
           (reinterpret_cast<uintptr_t>(d.weights->data)&3) ||
           overlaps(d.out,input) || overlaps(d.out,scratch) ||
           overlaps(d.out,g->routes_buffer) || overlaps(d.weights,g->routes_buffer) ||
           overlaps(scratch,d.weights))
            return fail(e,LIE_INVALID,"Invalid GLM prepared matrix buffers");
        for(uint32_t j=0;j<count;++j)
            if(overlaps(d.out,projection[j].weights) ||
               (i!=j && overlaps(d.out,projection[j].out)))
                return fail(e,LIE_INVALID,"Aliased GLM matrix projection group");
    }
    uint32_t previous_layout=UINT32_MAX;
    for(uint32_t n=0;n<count;++n) {
        const uint32_t i=group.order[n];const auto &p=group.plan[i];
        if(group.layout[i]!=previous_layout) {
            s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_mmq_pack_launch(g->stream,
                &p,input->data,routes,maps?maps->data:nullptr,scratch->data)),e);
            if(s!=LIE_OK)return s;
            previous_layout=group.layout[i];
        }
        s=checked(g,static_cast<hipError_t>(half_output?
            lie_glm53_qwen_mmq_kda_half_project_launch(g->stream,&p,
                projection[i].weights->data,scratch->data,projection[i].out->data):
            lie_glm53_qwen_mmq_project_launch(g->stream,&p,
                projection[i].weights->data,scratch->data,routes,maps?maps->data:nullptr,
                projection[i].out->data)),e);
        if(s!=LIE_OK)return s;
    }
    return complete(g,e);
#endif
}
extern "C" lie_status lie_glm53_gpu_qwen_mmq_group(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *input,
    const lie_glm53_mmq_projection *projection,uint32_t count,
    const lie_glm53_gpu_routes_ticket *ticket,lie_error *e) {
    return qwen_mmq_group_checked(g,scratch,input,projection,count,ticket,false,e);
}
extern "C" lie_status lie_glm53_gpu_qwen_mmq_kda_half(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *input,
    const lie_glm53_mmq_projection *projection,uint32_t count,lie_error *e) {
    return qwen_mmq_group_checked(g,scratch,input,projection,count,nullptr,true,e);
}

extern "C" lie_status lie_glm53_gpu_qwen_mmq(lie_glm53_gpu *g,
    const lie_glm53_mmq_plan *plan,lie_glm53_gpu_buffer *out,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *weights,
    const lie_glm53_gpu_buffer *input,const lie_glm53_gpu_buffer *ids,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
#if !LIE_GLM53_QWEN_MMQ
    (void)plan;(void)out;(void)scratch;(void)weights;(void)input;(void)ids;
    return fail(e,LIE_UNSUPPORTED,"GLM Qwen matrix candidate is not compiled");
#else
    if(!plan)return fail(e,LIE_INVALID,"Missing GLM matrix workspace plan");
    lie_glm53_mmq_plan p;
    s=lie_glm53_mmq_plan_make(plan->type,plan->columns,plan->rows,plan->tokens,
        plan->experts,plan->slots,plan->unique_inputs,plan->tile_columns,&p,e);
    if(s!=LIE_OK)return s;
    if(!has(g,out,p.output_bytes,true) || !has(g,scratch,p.scratch_bytes,true) ||
       !has(g,weights,p.weight_bytes) || !has(g,input,p.input_bytes) ||
       (p.experts>1?!has(g,ids,p.assignments*sizeof(int32_t)):ids!=nullptr) ||
       (reinterpret_cast<uintptr_t>(out->data)&3) ||
       (reinterpret_cast<uintptr_t>(scratch->data)&15) ||
       (reinterpret_cast<uintptr_t>(input->data)&15) ||
       (reinterpret_cast<uintptr_t>(weights->data)&3) ||
       (ids && (reinterpret_cast<uintptr_t>(ids->data)&3)) ||
       overlaps(out,scratch) || overlaps(out,weights) || overlaps(out,input) ||
       overlaps(out,ids) || overlaps(scratch,weights) ||
       overlaps(scratch,input) || overlaps(scratch,ids) ||
       overlaps(out,g->routes_buffer) || overlaps(scratch,g->routes_buffer) ||
       overlaps(input,g->routes_buffer) || overlaps(weights,g->routes_buffer))
        return fail(e,LIE_INVALID,"Invalid GLM matrix workspace buffers");
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_mmq_launch(g->stream,&p,
        weights->data,input->data,ids?reinterpret_cast<const int32_t *>(ids->data):nullptr,
        scratch->data,out->data)),e);
    return s==LIE_OK?complete(g,e):s;
#endif
}
