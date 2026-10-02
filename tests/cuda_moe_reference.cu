// SPDX-License-Identifier: MIT
// Independent scalar GPU checks; no CPU model forward or tensor-core helpers.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cstdint>
namespace {
__device__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__global__ void router_bound(const __nv_bfloat16 *x,const __nv_bfloat16 *w,unsigned rows,unsigned n,unsigned k,unsigned stride,double2 *out) {
    size_t at=static_cast<size_t>(blockIdx.x)*128+threadIdx.x;if (at>=static_cast<size_t>(rows)*n) return;
    size_t r=at/n,c=at%n;double sum=0,ab=0;
    for (unsigned i=0;i<k;++i) { double v=static_cast<double>(__bfloat162float(x[r*stride+i]))*__bfloat162float(w[c*k+i]);sum+=v;ab+=fabs(v); }
    double ku=k*0x1p-24;out[at]=make_double2(sum,ku/(1-ku)*ab);
}
__global__ void selection(const float *logits,unsigned experts,unsigned slots,int *picks,float *weights) {
    unsigned row=blockIdx.x;if (threadIdx.x) return;unsigned ne=experts-1;float top=0,sum=0,values[32];
    for (unsigned s=0;s<slots-1;++s) {
        float best=-CUDART_INF_F;int chosen=-1;
        for (unsigned e=0;e<ne;++e) {
            bool used=false;for (unsigned j=0;j<s;++j) used|=picks[static_cast<size_t>(row)*slots+j]==static_cast<int>(e);
            float v=logits[static_cast<size_t>(row)*experts+e];
            if (!used && (chosen<0 || v>best)) { chosen=e;best=v; }
        }
        if (!s) top=best;float ex=expf(best-top);sum+=ex;values[s]=ex;picks[static_cast<size_t>(row)*slots+s]=chosen;
    }
    for (unsigned s=0;s<slots-1;++s) weights[static_cast<size_t>(row)*slots+s]=bf(values[s]/sum);
    picks[static_cast<size_t>(row)*slots+slots-1]=ne;
    weights[static_cast<size_t>(row)*slots+slots-1]=bf(1.f/(1.f+expf(-bf(logits[static_cast<size_t>(row)*experts+ne]))));
}
__global__ void combine(const void *y,const float *weights,unsigned rows,unsigned slots,unsigned dims,unsigned bf16,__nv_bfloat16 *out) {
    size_t at=static_cast<size_t>(blockIdx.x)*128+threadIdx.x;if (at>=static_cast<size_t>(rows)*dims) return;
    size_t r=at/dims,d=at%dims;float acc=0;
    for (unsigned s=0;s<slots;++s) { size_t idx=(r*slots+s)*dims+d;
        float value=bf16?__bfloat162float(static_cast<const __nv_bfloat16*>(y)[idx]):static_cast<const float*>(y)[idx];
        acc=fmaf(value,weights[r*slots+s],acc); }
    out[at]=__float2bfloat16_rn(acc);
}
__global__ void shared_gate(const unsigned char *raw,unsigned k,__nv_bfloat16 *out) {
    unsigned i=blockIdx.x*128+threadIdx.x;if (i>=k) return;
    float q=(raw[i/2]>>(4*(i%2)))&15;
    const __nv_bfloat16 *s=reinterpret_cast<const __nv_bfloat16*>(raw+k/2),*b=s+k/32;
    out[i]=__float2bfloat16_rn(fmaf(q,__bfloat162float(s[i/32]),__bfloat162float(b[i/32])));
}
}
extern "C" cudaError_t lie_test_moe_router(const void *x,const void *w,unsigned rows,unsigned n,unsigned k,unsigned stride,void *out,cudaStream_t stream) {
    router_bound<<<(static_cast<size_t>(rows)*n+127)/128,128,0,stream>>>(static_cast<const __nv_bfloat16*>(x),static_cast<const __nv_bfloat16*>(w),rows,n,k,stride,static_cast<double2*>(out));return cudaGetLastError();
}
extern "C" cudaError_t lie_test_moe_select(const void *logits,unsigned rows,unsigned experts,unsigned slots,void *picks,void *weights,cudaStream_t stream) {
    selection<<<rows,1,0,stream>>>(static_cast<const float*>(logits),experts,slots,static_cast<int*>(picks),static_cast<float*>(weights));return cudaGetLastError();
}
extern "C" cudaError_t lie_test_moe_combine(const void *y,const void *weights,unsigned rows,unsigned slots,unsigned dims,unsigned bf16,void *out,cudaStream_t stream) {
    combine<<<(static_cast<size_t>(rows)*dims+127)/128,128,0,stream>>>(y,static_cast<const float*>(weights),rows,slots,dims,bf16,static_cast<__nv_bfloat16*>(out));return cudaGetLastError();
}
extern "C" cudaError_t lie_test_moe_shared_gate(const void *raw,unsigned k,void *out,cudaStream_t stream) {
    shared_gate<<<(k+127)/128,128,0,stream>>>(static_cast<const unsigned char*>(raw),k,static_cast<__nv_bfloat16*>(out));return cudaGetLastError();
}
