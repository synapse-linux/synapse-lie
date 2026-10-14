/* SPDX-License-Identifier: MIT */
/* Extend the owned BF16/Qwen-informed token grouping to the remaining actual
 * F32 router and Q8_0 K128 low-rank projections. Qwen SmallGemm has a different
 * dot4 tree; its F16 WMMA router narrows inputs. The selected MMQ loader reads
 * eight Q8 blocks/K256. None replaces this original F32 body silently.
 * No upstream context, allocator, new encoding or global scratch is imported.
 * Compiled candidate only: GPU numerical/model/performance remain unproven. */
template<uint32_t TYPE>
__global__ static void direct_group(float *out,const unsigned char *w,
    const float *x,unsigned k,unsigned m,unsigned tokens,size_t stride) {
    unsigned lane=threadIdx.x&31,row=blockIdx.x*8+(threadIdx.x>>5);
    if(row>=m)return;
    unsigned first=blockIdx.y*4;
    const unsigned char *weight=w+(size_t)row*stride;
    float sum[4]={0,0,0,0};
    for(unsigned i=lane;i<k;i+=32) {
        float v=original_value(weight,TYPE,i);
#pragma unroll
        for(unsigned token=0;token<4;++token)if(first+token<tokens)
            sum[token]=fmaf(v,x[(size_t)(first+token)*k+i],sum[token]);
    }
#pragma unroll
    for(unsigned token=0;token<4;++token) {
        float result=warp_sum_f32(sum[token]);
        if(!lane && first+token<tokens)out[(size_t)(first+token)*m+row]=result;
    }
}
extern "C" lie_status lie_glm53_gpu_direct_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,uint32_t type,
    uint32_t k,uint32_t m,const lie_glm53_gpu_buffer *x,uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if((type!=0 && type!=8) || !batch_count(tokens) || !k || k>16384 || k%32 ||
       (type==8 && k!=128) || !m || m>8192)
        return fail(e,LIE_INVALID,"Invalid Flash direct batch projection geometry");
    const size_t stride=row_bytes(type,k);
    if(!has(g,out,(size_t)tokens*m*4,true) ||
       !has(g,w,(size_t)m*stride) || !has(g,x,(size_t)tokens*k*4) ||
       (reinterpret_cast<uintptr_t>(w->data)&(type==0?3:1)) ||
       (reinterpret_cast<uintptr_t>(x->data)&3) || overlaps(out,w) || overlaps(out,x) ||
       overlaps(out,g->routes_buffer) || overlaps(w,g->routes_buffer) ||
       overlaps(x,g->routes_buffer))
        return fail(e,LIE_INVALID,"Invalid Flash direct batch projection buffers");
    if(type==0)hipLaunchKernelGGL((direct_group<0>),dim3((m+7)/8,(tokens+3)/4),
        dim3(256),0,g->stream,out->data,reinterpret_cast<const unsigned char *>(w->data),
        x->data,k,m,tokens,stride);
    else hipLaunchKernelGGL((direct_group<8>),dim3((m+7)/8,(tokens+3)/4),
        dim3(256),0,g->stream,out->data,reinterpret_cast<const unsigned char *>(w->data),
        x->data,k,m,tokens,stride);
    return complete(g,e);
}
extern "C" lie_status lie_glm53_gpu_router_matrix(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,uint32_t k,uint32_t m,
    const lie_glm53_gpu_buffer *x,uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
#if !LIE_GLM53_QWEN_MMQ
    (void)out;(void)w;(void)k;(void)m;(void)x;(void)tokens;
    return fail(e,LIE_UNSUPPORTED,"Flash F32 router matrix is not compiled");
#else
    if(!batch_count(tokens) || k!=4096 || m!=288 ||
       !has(g,out,(size_t)tokens*m*4,true) || !has(g,w,(size_t)m*k*4) ||
       !has(g,x,(size_t)tokens*k*4) ||
       (reinterpret_cast<uintptr_t>(out->data)&3) ||
       (reinterpret_cast<uintptr_t>(w->data)&15) ||
       (reinterpret_cast<uintptr_t>(x->data)&15) ||
       overlaps(out,w) || overlaps(out,x) || overlaps(out,g->routes_buffer) ||
       overlaps(w,g->routes_buffer) || overlaps(x,g->routes_buffer))
        return fail(e,LIE_INVALID,"Invalid Flash F32 router matrix buffers");
    s=checked(g,static_cast<hipError_t>(lie_glm53_router_matrix_launch(g->stream,
        out->data,w->data,x->data,k,m,tokens)),e);
    return s==LIE_OK?complete(g,e):s;
#endif
}
