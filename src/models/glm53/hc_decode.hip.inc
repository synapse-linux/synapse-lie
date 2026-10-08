/* SPDX-License-Identifier: MIT */
/* Original LIE BF16 matvec arithmetic, specialized to the actual Flash mHC
 * shape. Distribute its24 waves over24 blocks instead of three eight-wave
 * blocks. Four pending input/weight loads retain every original lane FMA. */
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
    hipLaunchKernelGGL(hc_decode_bf16,dim3(24),dim3(32),0,g->stream,out->data,
        reinterpret_cast<const uint16_t *>(weights->data),x->data);
    return complete(g,e);
}
