/* SPDX-License-Identifier: MIT */
/* Original LIE BF16 matvec arithmetic, specialized to the actual Flash mHC
 * shape. Distribute its24 waves over24 blocks instead of three eight-wave
 * blocks. Four pending input/weight loads retain every original lane FMA. */
#ifndef LIE_GLM53_HC_DECODE_WIDE_WARP
#define LIE_GLM53_HC_DECODE_WIDE_WARP 0
#endif
#if !LIE_GLM53_HC_DECODE_WIDE_WARP
__global__ static void hc_decode_bf16(float *out,const uint16_t *weights,
    const float *x) {
    const unsigned lane=threadIdx.x,row=blockIdx.x;
    const uint16_t *w=weights+(size_t)row*16384;
    float sum=0;
    for(unsigned i=lane;i<16384;i+=128) {
        float a[4],v[4];
#pragma unroll
        for(unsigned j=0;j<4;++j) {
            a[j]=x[i+j*32];
            v[j]=__uint_as_float((uint32_t)w[i+j*32]<<16);
        }
#pragma unroll
        for(unsigned j=0;j<4;++j)sum=fmaf(v[j],a[j],sum);
    }
    sum=warp_sum_f32(sum);
    if(!lane)out[row]=sum;
}
#else
/* Kyojin-inspired row cooperation for the same original BF16 mHC matrix.
 * Four waves share one output row. Each lane accumulates one quarter as many
 * elements as the single-wave kernel; the four partial sums are joined in a
 * second wave reduction. This is decode-only and keeps stored weights and
 * activation precision unchanged. The reduction association differs, so its
 * output delta is diagnostic rather than a performance eligibility gate. */
__global__ static void hc_decode_bf16_wide(float *out,const uint16_t *weights,
    const float *x) {
    __shared__ float partial[4];
    const unsigned lane=threadIdx.x&31u;
    const unsigned wave=threadIdx.x>>5;
    const unsigned row=blockIdx.x;
    const uint16_t *w=weights+(size_t)row*16384;
    float sum=0.0f;
    for(unsigned i=wave*32u+lane;i<16384;i+=128u) {
        const float a=x[i];
        const float v=__uint_as_float((uint32_t)w[i]<<16);
        sum=fmaf(v,a,sum);
    }
    sum=warp_sum_f32(sum);
    if(!lane)partial[wave]=sum;
    __syncthreads();
    if(!wave) {
        const float v=lane<4u?partial[lane]:0.0f;
        const float total=warp_sum_f32(v);
        if(!lane)out[row]=total;
    }
}
#endif
extern "C" lie_status lie_glm53_gpu_hc_decode(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *weights,
    const lie_glm53_gpu_buffer *x,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!has(g,out,24*4,true) || !has(g,weights,24*16384*2) || !has(g,x,16384*4) ||
       (reinterpret_cast<uintptr_t>(weights->data)&1) ||
       (reinterpret_cast<uintptr_t>(x->data)&3) || overlaps(out,weights) ||
       overlaps(out,x) || overlaps(out,g->routes_buffer) ||
       overlaps(weights,g->routes_buffer) || overlaps(x,g->routes_buffer))
        return fail(e,LIE_INVALID,"Invalid Flash BF16 mHC decode projection");
#if LIE_GLM53_HC_DECODE_WIDE_WARP
    hipLaunchKernelGGL(hc_decode_bf16_wide,dim3(24),dim3(128),0,g->stream,
        out->data,reinterpret_cast<const uint16_t *>(weights->data),x->data);
#else
    hipLaunchKernelGGL(hc_decode_bf16,dim3(24),dim3(32),0,g->stream,out->data,
        reinterpret_cast<const uint16_t *>(weights->data),x->data);
#endif
    return complete(g,e);
}
