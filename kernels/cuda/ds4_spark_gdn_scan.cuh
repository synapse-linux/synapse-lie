// SPDX-License-Identifier: MIT
// Adapted from matrixfede/ds4 31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e,
// ds4_qwen4_cuda.cuh::gdn_scan and ds4_gpu_qwen4_gdn_scan_tensor.
// Upstream license: third_party/ds4-spark-top5/LICENSE.
// LIE uses separate prepared Q/K/V loans, BF16 V/Y and out-of-place state.
// The source warp mapping, row policy and XOR reductions are retained.
#ifndef LIE_DS4_SPARK_GDN_SCAN_CUH
#define LIE_DS4_SPARK_GDN_SCAN_CUH
namespace lie_ds4_gdn {
__device__ __forceinline__ float sum(float x) {
    for(int d=16;d;d>>=1)x+=__shfl_xor_sync(0xffffffffu,x,d);
    return x;
}
template<unsigned ROWS,bool GUARDED>
__global__ void scan(const float *q,const float *k,const __nv_bfloat16 *v,
    const float *a,const float *b,const float *state_in,float *state_out,
    __nv_bfloat16 *out,unsigned T,unsigned Hk,unsigned Hv,
    const unsigned *guard,unsigned convention) {
    if constexpr(GUARDED) { if(*guard)return; }
    constexpr unsigned D=128,npt=4;
    const unsigned dv=(blockIdx.x*4+threadIdx.x/32)*ROWS,h=blockIdx.y;
    if(dv>=D)return;
    const unsigned k0=(threadIdx.x&31)*npt;
    const unsigned kh=convention==LIE_GDN_GGUF_TILED?h%Hk:h/(Hv/Hk);
    const size_t idx=((size_t)h*D+dv)*D+k0;
    float s[ROWS][npt];
#pragma unroll
    for(unsigned r=0;r<ROWS;++r)
#pragma unroll
        for(unsigned i=0;i<npt;++i)s[r][i]=state_in[idx+(size_t)r*D+i];
    for(unsigned t=0;t<T;++t) {
        const float *qr=q+((size_t)t*Hk+kh)*D+k0;
        const float *kr=k+((size_t)t*Hk+kh)*D+k0;
        const float decay=a[(size_t)t*Hv+h],beta=b[(size_t)t*Hv+h];
#pragma unroll
        for(unsigned r=0;r<ROWS;++r) {
            const float value=__bfloat162float(v[((size_t)t*Hv+h)*D+dv+r]);
            float u=0;
#pragma unroll
            for(unsigned i=0;i<npt;++i){s[r][i]*=decay;u+=s[r][i]*kr[i];}
            const float delta=(value-sum(u))*beta;
            float o=0;
#pragma unroll
            for(unsigned i=0;i<npt;++i){s[r][i]+=kr[i]*delta;o+=s[r][i]*qr[i];}
            o=sum(o);
            if(!(threadIdx.x&31))out[((size_t)t*Hv+h)*D+dv+r]=__float2bfloat16_rn(o);
        }
    }
#pragma unroll
    for(unsigned r=0;r<ROWS;++r)
#pragma unroll
        for(unsigned i=0;i<npt;++i)state_out[idx+(size_t)r*D+i]=s[r][i];
}
template<unsigned ROWS,bool GUARDED>
static void launch(const lie_cuda_gdn_args *a,lie_cuda_span guard) {
    scan<ROWS,GUARDED><<<dim3(128/(4*ROWS),a->nv),128,0,gs(a)>>>(
        gp<float>(a,LIE_GDN_Q),gp<float>(a,LIE_GDN_K),gp<__nv_bfloat16>(a,LIE_GDN_V),
        gp<float>(a,LIE_GDN_G),gp<float>(a,LIE_GDN_BETA),gp<float>(a,LIE_GDN_STATE_IN),
        gp<float>(a,LIE_GDN_STATE_OUT),gp<__nv_bfloat16>(a,LIE_GDN_Y),
        a->rows,a->nk,a->nv,(const unsigned *)guard.data,a->convention);
}
static lie_status enqueue(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    if(guard.data) {
        if(a->rows>8)launch<4,true>(a,guard);else launch<1,true>(a,guard);
    } else {
        if(a->rows>8)launch<4,false>(a,guard);else launch<1,false>(a,guard);
    }
    return gr(cudaGetLastError(),e);
}
} // namespace lie_ds4_gdn
#endif
