/* SPDX-License-Identifier: MIT */
/* Qwen SmallGemm token grouping and Gufo DeepSeek HC scheduling were reviewed
 * at pin f783fedb. Retain LIE's BF16 weights, F32 activations, explicit FMA
 * lane/column order, zero-initialized collapse and exact20-pass split body.
 * Gufo's fused RMS tree and initial-product collapse are not substituted.
 * These source candidates have no GPU/numerical/performance qualification. */
template<unsigned GROUP_TOKENS>
__global__ static void bf16_group(float *out,const unsigned char *w,
    const float *x,unsigned k,unsigned m,unsigned tokens) {
    unsigned lane=threadIdx.x&31,row=blockIdx.x*8+(threadIdx.x>>5);
    if(row>=m)return;
    unsigned first=blockIdx.y*GROUP_TOKENS;
    const unsigned char *weight=w+(size_t)row*k*2;
    float sum[GROUP_TOKENS]={};
    for(unsigned i=lane;i<k;i+=32) {
        float v=original_value(weight,30,i);
#pragma unroll
        for(unsigned token=0;token<GROUP_TOKENS;++token)if(first+token<tokens)
            sum[token]=fmaf(v,x[(size_t)(first+token)*k+i],sum[token]);
    }
#pragma unroll
    for(unsigned token=0;token<GROUP_TOKENS;++token) {
        float result=warp_sum_f32(sum[token]);
        if(!lane && first+token<tokens)out[(size_t)(first+token)*m+row]=result;
    }
}
extern "C" lie_status lie_glm53_gpu_bf16_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,
    uint32_t k,uint32_t m,const lie_glm53_gpu_buffer *x,uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!batch_count(tokens) || !k || k>16384 || k%32 || !m || m>4096 ||
       !has(g,out,(size_t)tokens*m*4,true) ||
       !has(g,w,(size_t)m*k*2) || !has(g,x,(size_t)tokens*k*4) ||
       (reinterpret_cast<uintptr_t>(w->data)&1) || (reinterpret_cast<uintptr_t>(x->data)&3) ||
       overlaps(out,w) || overlaps(out,x) || overlaps(out,g->routes_buffer) ||
       overlaps(w,g->routes_buffer) || overlaps(x,g->routes_buffer))
        return fail(e,LIE_INVALID,"Invalid Flash grouped BF16 projection");
#if LIE_GLM53_BF16_GROUP8
    const bool index_shape=(k==1536 && m==4096) ||
        (k==4096 && (m==128 || m==32));
    if(index_shape) {
        hipLaunchKernelGGL(bf16_group<8>,dim3((m+7)/8,(tokens+7)/8),dim3(256),0,g->stream,
            out->data,reinterpret_cast<const unsigned char *>(w->data),x->data,k,m,tokens);
    } else
#endif
        hipLaunchKernelGGL(bf16_group<4>,dim3((m+7)/8,(tokens+3)/4),dim3(256),0,g->stream,
            out->data,reinterpret_cast<const unsigned char *>(w->data),x->data,k,m,tokens);
    return complete(g,e);
}
extern "C" lie_status lie_glm53_gpu_bf16_matrix(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,
    uint32_t k,uint32_t m,const lie_glm53_gpu_buffer *x,uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
#if !LIE_GLM53_QWEN_MMQ
    (void)out;(void)w;(void)k;(void)m;(void)x;(void)tokens;
    return fail(e,LIE_UNSUPPORTED,"Flash BF16 matrix candidate is not compiled");
#else
    if(!batch_count(tokens) || !k || k>16384 || k%32 || !m || m>4096 ||
       !has(g,out,(size_t)tokens*m*4,true) || !has(g,w,(size_t)m*k*2) ||
       !has(g,x,(size_t)tokens*k*4) || (reinterpret_cast<uintptr_t>(out->data)&3) ||
       (reinterpret_cast<uintptr_t>(w->data)&15) || (reinterpret_cast<uintptr_t>(x->data)&15) ||
       overlaps(out,w) || overlaps(out,x) || overlaps(out,g->routes_buffer) ||
       overlaps(w,g->routes_buffer) || overlaps(x,g->routes_buffer))
        return fail(e,LIE_INVALID,"Invalid Flash BF16 matrix buffers");
    s=checked(g,static_cast<hipError_t>(lie_glm53_bf16_matrix_launch(g->stream,
        out->data,w->data,x->data,k,m,tokens)),e);
    return s==LIE_OK?complete(g,e):s;
#endif
}
__device__ __forceinline__ static void hc_coefficients(float *out,const float *mix,
    const float *scale,const float *base) {
#include "hc_split_body.hip.inc"
}
__global__ static void hc_split_collapse(float *out,float *split,const float *mix,
    const float *residual,const float *scale,const float *base) {
    unsigned token=blockIdx.x,tid=threadIdx.x;
    __shared__ float coefficients[24];
    if(!tid)hc_coefficients(coefficients,mix+(size_t)token*24,scale,base);
    __syncthreads();
    if(tid<24)split[(size_t)token*24+tid]=coefficients[tid];
    for(unsigned d=tid*4;d<4096;d+=blockDim.x*4) {
        float4 sum=make_float4(0,0,0,0);
        for(unsigned h=0;h<4;++h) {
            float4 v=*reinterpret_cast<const float4 *>(residual+((size_t)token*4+h)*4096+d);
            sum.x+=v.x*coefficients[h];sum.y+=v.y*coefficients[h];
            sum.z+=v.z*coefficients[h];sum.w+=v.w*coefficients[h];
        }
        *reinterpret_cast<float4 *>(out+(size_t)token*4096+d)=sum;
    }
}
extern "C" lie_status lie_glm53_gpu_hc_pre_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *split,const lie_glm53_gpu_buffer *mix,
    const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *scale,
    const lie_glm53_gpu_buffer *base,uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!batch_count(tokens))return fail(e,LIE_INVALID,"Invalid Flash fused mHC token count");
    const lie_glm53_gpu_buffer *b[]={out,split,mix,residual,scale,base};
    const size_t bytes[]={tokens*16384ull,tokens*96ull,tokens*96ull,tokens*65536ull,12,96};
    for(unsigned i=0;i<6;++i) {
        if(!has(g,b[i],bytes[i],i<2) ||
           (reinterpret_cast<uintptr_t>(b[i]->data)&((i==0 || i==3)?15:3)) ||
           overlaps(b[i],g->routes_buffer))
            return fail(e,LIE_INVALID,"Invalid Flash fused mHC buffers");
        for(unsigned j=0;j<i;++j)if(overlaps(b[i],b[j]))
            return fail(e,LIE_INVALID,"Aliased Flash fused mHC buffers");
    }
    hipLaunchKernelGGL(hc_split_collapse,dim3(tokens),dim3(256),0,g->stream,
        out->data,split->data,mix->data,residual->data,scale->data,base->data);
    return complete(g,e);
}
__global__ static void hc_expand_vec4(float *out,const float *block,
    const float *residual,const float *split) {
    unsigned token=blockIdx.y,d=(blockIdx.x*blockDim.x+threadIdx.x)*4;
    const size_t row=(size_t)token*4096,hc=(size_t)token*16384;
    float4 v=*reinterpret_cast<const float4 *>(block+row+d),r[4];
    for(unsigned src=0;src<4;++src)
        r[src]=*reinterpret_cast<const float4 *>(residual+hc+(size_t)src*4096+d);
    const float *coefficients=split+(size_t)token*24;
    for(unsigned h=0;h<4;++h) {
        float post=coefficients[4+h];
        float4 sum=make_float4(v.x*post,v.y*post,v.z*post,v.w*post);
        for(unsigned src=0;src<4;++src) {
            float c=coefficients[8+src*4+h];
            sum.x+=c*r[src].x;sum.y+=c*r[src].y;
            sum.z+=c*r[src].z;sum.w+=c*r[src].w;
        }
        *reinterpret_cast<float4 *>(out+hc+(size_t)h*4096+d)=sum;
    }
}
