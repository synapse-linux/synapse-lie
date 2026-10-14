/* SPDX-License-Identifier: MIT */
extern "C" lie_status lie_glm53_gpu_q8_reconstruct(lie_glm53_gpu *g,
    const lie_glm53_q8_recon_plan *plan,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *weights,const lie_glm53_gpu_buffer *input,
    lie_glm53_gpu_buffer *workspace,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    lie_glm53_q8_recon_plan p;
    if(!plan)return fail(e,LIE_INVALID,"Missing original-Q8 reconstruction plan");
    s=lie_glm53_q8_recon_plan_make(plan->columns,plan->rows,plan->tokens,&p,e);
    if(s!=LIE_OK)return s;
    if(!has(g,out,p.output_bytes,true) || !has(g,weights,p.weight_bytes) ||
       !has(g,input,p.input_bytes) || !has(g,workspace,p.workspace_bytes,true) ||
       (reinterpret_cast<uintptr_t>(out->data)&15) ||
       (reinterpret_cast<uintptr_t>(weights->data)&1) ||
       (reinterpret_cast<uintptr_t>(input->data)&15) ||
       (reinterpret_cast<uintptr_t>(workspace->data)&255) ||
       overlaps(out,weights) || overlaps(out,input) || overlaps(out,workspace) ||
       overlaps(weights,input) || overlaps(weights,workspace) ||
       overlaps(input,workspace) || overlaps(out,g->routes_buffer) ||
       overlaps(weights,g->routes_buffer) || overlaps(input,g->routes_buffer) ||
       overlaps(workspace,g->routes_buffer))
        return fail(e,LIE_INVALID,"Invalid original-Q8 reconstruction buffers");
    int rc=lie_glm53_q8_recon_hgemm_launch(g->stream,g->q8_hgemm,&p,
        input->data,weights->data,out->data,workspace->data);
    if(rc) {
        g->failed=true;
        if(e)std::snprintf(e->message,sizeof(e->message),
            "Original-Q8 reconstruction GEMM stage %d failed",rc);
        return LIE_BACKEND_FAILED;
    }
    return complete(g,e);
}
