/* SPDX-License-Identifier: MIT */
/* Batched launch shapes of the existing owned numerical bodies. HC Gufo
 * reference b527bf3c is reviewed: use its token-major scheduling, retain this
 * graph's BF16 mix projection, F32 activations and RMS reduction association.
 * Its fused normalization changes that tree and is deliberately not copied. */
static bool batch_count(uint32_t n) {return n && n<=LIE_GLM53_MAX_BATCH_TOKENS;}
#include "hc_batch.hip.inc"
#include "direct_batch.hip.inc"
extern "C" lie_status lie_glm53_gpu_matrix_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,uint32_t type,
    uint32_t k,uint32_t m,uint32_t heads,const lie_glm53_gpu_buffer *x,
    uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;size_t stride=row_bytes(type,k);
    if(!batch_count(tokens) || !stride || !k || k>16384 || !m || m>154880 ||
       !heads || heads>64 || !has(g,w,stride*m*heads) ||
       !has(g,x,(size_t)tokens*heads*k*4) || !has(g,out,(size_t)tokens*heads*m*4,true) ||
       overlaps(out,x) || overlaps(out,w))return fail(e,LIE_INVALID,"Invalid Flash batched original projection");
    hipLaunchKernelGGL(matrix_vector,dim3((m+7)/8,heads,tokens),dim3(256),0,g->stream,
        out->data,reinterpret_cast<const unsigned char *>(w->data),x->data,type,k,m,stride,0);
    return complete(g,e);
}
__global__ static void batch_embeddings(float *out,const unsigned char *w,const int32_t *ids) {
    unsigned d=blockIdx.x*blockDim.x+threadIdx.x,t=blockIdx.y;
    if(d<4096)out[(size_t)t*4096+d]=original_value(w+(size_t)ids[t]*(4096/32*34),8,d);
}
extern "C" lie_status lie_glm53_gpu_embedding_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,
    const lie_glm53_gpu_buffer *ids,uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    /* IDs have been fully validated by C17 before their owned upload. */
    if(!batch_count(tokens) || !has(g,out,(size_t)tokens*4096*4,true) ||
       !has(g,w,(size_t)154880*(4096/32*34)) || !has(g,ids,tokens*4ull) ||
       overlaps(out,w) || overlaps(out,ids))return fail(e,LIE_INVALID,"Invalid Flash batched embedding");
    hipLaunchKernelGGL(batch_embeddings,dim3(16,tokens),dim3(256),0,g->stream,
        out->data,reinterpret_cast<const unsigned char *>(w->data),
        reinterpret_cast<const int32_t *>(ids->data));
    return complete(g,e);
}
extern "C" lie_status lie_glm53_gpu_rms_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *x,
    const lie_glm53_gpu_buffer *w,uint32_t width,uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;size_t bytes=(size_t)tokens*width*4;
    if(!batch_count(tokens) || !width || width>16384 || !has(g,out,bytes,true) ||
       !has(g,x,bytes) || (w && !has(g,w,width*4ull)) || overlaps(out,w) ||
       (out!=x && overlaps(out,x)))return fail(e,LIE_INVALID,"Invalid Flash batched RMS");
    hipLaunchKernelGGL(rms_vector,dim3(tokens),dim3(256),0,g->stream,
        out->data,x->data,w?w->data:nullptr,width,1e-5f);
    return complete(g,e);
}
extern "C" lie_status lie_glm53_gpu_swiglu_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *a,
    const lie_glm53_gpu_buffer *b,uint32_t elements,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!elements || elements>4096u*8*2048 || !has(g,out,(size_t)elements*4,true) ||
       !has(g,a,(size_t)elements*4) || !has(g,b,(size_t)elements*4) ||
       (out!=a && overlaps(out,a)) || (out!=b && overlaps(out,b)))
        return fail(e,LIE_INVALID,"Invalid Flash batched clipped SwiGLU");
    hipLaunchKernelGGL(swiglu_vector,dim3((elements+255)/256),dim3(256),0,g->stream,
        out->data,a->data,b->data,elements,10.0f);
    return complete(g,e);
}
extern "C" lie_status lie_glm53_gpu_hc_batch(lie_glm53_gpu *g,uint32_t op,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *a,
    const lie_glm53_gpu_buffer *b,const lie_glm53_gpu_buffer *c,
    uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!batch_count(tokens) || overlaps(out,a) || overlaps(out,b) || overlaps(out,c))
        return fail(e,LIE_INVALID,"Invalid Flash batched mHC alias or count");
    const size_t row=(size_t)tokens*4096*4,hc=row*4,split=(size_t)tokens*24*4;
    switch(op) {
    case GLM_HC_SPLIT_BATCH:
        if(!has(g,out,split,true) || !has(g,a,split) || !has(g,b,12) || !has(g,c,96))break;
        hipLaunchKernelGGL(hc_split,dim3(tokens),dim3(1),0,g->stream,out->data,a->data,b->data,c->data);
        return complete(g,e);
    case GLM_HC_COLLAPSE_BATCH:
        if(!has(g,out,row,true) || !has(g,a,hc) || !has(g,b,split) || c)break;
        hipLaunchKernelGGL(hc_collapse,dim3(16,tokens),dim3(256),0,g->stream,out->data,a->data,b->data,4096,0);
        return complete(g,e);
    case GLM_HC_EXPAND_BATCH:
        if(!has(g,out,hc,true) || !has(g,a,row) || !has(g,b,hc) || !has(g,c,split) ||
           (reinterpret_cast<uintptr_t>(out->data)&15) ||
           (reinterpret_cast<uintptr_t>(a->data)&15) ||
           (reinterpret_cast<uintptr_t>(b->data)&15) ||
           (reinterpret_cast<uintptr_t>(c->data)&3))break;
        hipLaunchKernelGGL(hc_expand_vec4,dim3(4,tokens),dim3(256),0,g->stream,out->data,a->data,b->data,c->data);
        return complete(g,e);
    case GLM_HC_REPEAT_BATCH:
        if(!has(g,out,hc,true) || !has(g,a,row) || b || c)break;
        hipLaunchKernelGGL(hc_repeat,dim3(64,tokens),dim3(256),0,g->stream,out->data,a->data,4096);
        return complete(g,e);
    case GLM_HC_LAST_MEAN:
        if(!has(g,out,4096*4,true) || !has(g,a,hc) || b || c)break;
        hipLaunchKernelGGL(hc_collapse,dim3(16),dim3(256),0,g->stream,
            out->data,a->data+(size_t)(tokens-1)*16384,nullptr,4096,1);
        return complete(g,e);
    case GLM_HC_MEAN_BATCH:
        if(!has(g,out,row,true) || !has(g,a,hc) || b || c)break;
        hipLaunchKernelGGL(hc_collapse,dim3(16,tokens),dim3(256),0,g->stream,
            out->data,a->data,nullptr,4096,1);
        return complete(g,e);
    default:break;
    }
    return fail(e,LIE_INVALID,"Invalid Flash batched mHC buffers or operation");
}
__global__ static void route_fault(uint32_t *fault,const int32_t *ids,const float *weights) {
    unsigned t=blockIdx.x;
    for(unsigned slot=0;slot<8;++slot)if(ids[t*8+slot]<0 || ids[t*8+slot]>=288 ||
        !isfinite(weights[t*8+slot]))atomicOr(fault,1u);
}
extern "C" lie_status lie_glm53_gpu_route_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *ids,lie_glm53_gpu_buffer *weights,lie_glm53_gpu_buffer *fault,
    const lie_glm53_gpu_buffer *logits,const lie_glm53_gpu_buffer *bias,
    uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!batch_count(tokens) || !has(g,ids,tokens*32ull,true) ||
       !has(g,weights,tokens*32ull,true) || !has(g,fault,4,true) ||
       !has(g,logits,tokens*1152ull) || !has(g,bias,1152))
        return fail(e,LIE_INVALID,"Invalid Flash batched router");
    const lie_glm53_gpu_buffer *all[]={ids,weights,fault,logits,bias};
    for(unsigned i=0;i<3;++i)for(unsigned j=i+1;j<5;++j)
        if(overlaps(all[i],all[j]))return fail(e,LIE_INVALID,"Aliased Flash batched router");
#if LIE_GLM53_ROUTE_TOP8_WAVE
    hipLaunchKernelGGL(route_top8_wave,dim3(tokens),dim3(32),0,g->stream,
        reinterpret_cast<int32_t *>(ids->data),weights->data,logits->data,bias->data);
#else
    hipLaunchKernelGGL(route_top8,dim3(tokens),dim3(1),0,g->stream,
        reinterpret_cast<int32_t *>(ids->data),weights->data,logits->data,bias->data);
#endif
    s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
    hipLaunchKernelGGL(route_fault,dim3(tokens),dim3(1),0,g->stream,
        reinterpret_cast<uint32_t *>(fault->data),reinterpret_cast<const int32_t *>(ids->data),weights->data);
    return complete(g,e);
}
__global__ static void experts_combine(float *out,const float *experts,
    const float *weights,const float *shared) {
    unsigned d=blockIdx.x*blockDim.x+threadIdx.x,t=blockIdx.y;
    if(d>=4096)return;
    float sum=0;
    for(unsigned slot=0;slot<8;++slot)
        sum=sum+experts[((size_t)t*8+slot)*4096+d]*weights[t*8+slot];
    out[(size_t)t*4096+d]=sum+shared[(size_t)t*4096+d]*1.0f;
}
#if LIE_GLM53_Q2_HALF_OUTPUT
/* The routed Q2 producer stores the inverse-scaled result with one RN-even
 * F16 boundary. Preserve the original slot and shared-expert sum order. */
__global__ static void experts_combine_half(float *out,const __half *experts,
    const float *weights,const float *shared) {
    unsigned d=blockIdx.x*blockDim.x+threadIdx.x,t=blockIdx.y;
    if(d>=4096)return;
    float sum=0;
    for(unsigned slot=0;slot<8;++slot)
        sum=sum+__half2float(experts[((size_t)t*8+slot)*4096+d])*weights[t*8+slot];
    out[(size_t)t*4096+d]=sum+shared[(size_t)t*4096+d]*1.0f;
}
#endif
extern "C" lie_status lie_glm53_gpu_combine_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *experts,
    const lie_glm53_gpu_buffer *weights,const lie_glm53_gpu_buffer *shared,
    uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!batch_count(tokens) || !has(g,out,tokens*16384ull,true) ||
       !has(g,experts,tokens*131072ull) || !has(g,weights,tokens*32ull) ||
       !has(g,shared,tokens*16384ull) || overlaps(out,experts) ||
       overlaps(out,weights) || overlaps(out,shared))
        return fail(e,LIE_INVALID,"Invalid Flash ordered expert combination");
#if LIE_GLM53_Q2_HALF_OUTPUT
    hipLaunchKernelGGL(experts_combine_half,dim3(16,tokens),dim3(256),0,g->stream,
        out->data,reinterpret_cast<const __half *>(experts->data),
        weights->data,shared->data);
#else
    hipLaunchKernelGGL(experts_combine,dim3(16,tokens),dim3(256),0,g->stream,
        out->data,experts->data,weights->data,shared->data);
#endif
    return complete(g,e);
}
