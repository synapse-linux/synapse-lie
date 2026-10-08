/* SPDX-License-Identifier: MIT */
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
       (reinterpret_cast<uintptr_t>(scratch->data)&15) ||
       (reinterpret_cast<uintptr_t>(input->data)&15) ||
       (reinterpret_cast<uintptr_t>(weights->data)&3) ||
       (ids && (reinterpret_cast<uintptr_t>(ids->data)&3)) ||
       overlaps(out,scratch) || overlaps(out,weights) || overlaps(out,input) ||
       overlaps(out,ids) || overlaps(scratch,weights) ||
       overlaps(scratch,input) || overlaps(scratch,ids))
        return fail(e,LIE_INVALID,"Invalid GLM matrix workspace buffers");
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_mmq_launch(g->stream,&p,
        weights->data,input->data,ids?reinterpret_cast<const int32_t *>(ids->data):nullptr,
        scratch->data,out->data)),e);
    return s==LIE_OK?complete(g,e):s;
#endif
}
