// SPDX-License-Identifier: MIT
// Keyed draw/order follow the C17 sampler and the pinned TensorFold exact sampler.
// TensorFold MIT notice: third_party/TensorFold-LICENSE. No ATen/Triton runtime.
#include "lie/cuda_sampling.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
namespace {
struct candidate { float value;unsigned id; };
__device__ bool better(candidate a,candidate b) { return a.value>b.value || (a.value==b.value && a.id<b.id); }
__device__ candidate maximum(candidate c,candidate *warps) {
    for(int d=16;d;d/=2) {
        candidate other={__shfl_down_sync(0xffffffffu,c.value,d),__shfl_down_sync(0xffffffffu,c.id,d)};
        if((threadIdx.x&31)+d<32 && better(other,c))c=other;
    }
    if(!(threadIdx.x&31))warps[threadIdx.x/32]=c;
    __syncthreads();
    if(threadIdx.x<32) {
        c=threadIdx.x<8?warps[threadIdx.x]:candidate{-INFINITY,UINT32_MAX};
        for(int d=16;d;d/=2) {
            candidate other={__shfl_down_sync(0xffffffffu,c.value,d),__shfl_down_sync(0xffffffffu,c.id,d)};
            if(threadIdx.x+d<32 && better(other,c))c=other;
        }
        if(!threadIdx.x)warps[0]=c;
    }
    __syncthreads();return warps[0];
}
__global__ void rows(const __nv_bfloat16 *logits,unsigned vocab,unsigned k,candidate *out,unsigned *errors) {
    __shared__ candidate warps[8];__shared__ unsigned bad;
    if(!threadIdx.x)bad=0;__syncthreads();
    candidate own[4];unsigned base=blockIdx.x*1024+threadIdx.x;
    for(unsigned j=0;j<4;++j) {
        unsigned id=base+j*256;float v=id<vocab?__bfloat162float(logits[id]):-INFINITY;
        if(isnan(v) || v==INFINITY) { atomicOr(&bad,1u);v=-INFINITY; }
        own[j]={v,id<vocab?id:UINT32_MAX};
    }
    for(unsigned n=0;n<k;++n) {
        candidate c={-INFINITY,UINT32_MAX};
        for(unsigned j=0;j<4;++j)if(better(own[j],c))c=own[j];
        c=maximum(c,warps);
        if(!threadIdx.x)out[blockIdx.x*k+n]=c;
        for(unsigned j=0;j<4;++j)if(own[j].id==c.id)own[j]={-INFINITY,UINT32_MAX};
        __syncthreads();
    }
    if(!threadIdx.x)errors[blockIdx.x]=bad;
}
__device__ unsigned long long mix(unsigned long long x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);
}
__device__ double uniform(unsigned long long seed,unsigned long long position,unsigned id) {
    auto x=mix(seed+0x9e3779b97f4a7c15ULL);x=mix(x^(position*0xd1b54a32d192ed03ULL));x=mix(x^id);
    return (double)(x>>11)*0x1p-53+0x1p-54;
}
// Same <=64 binary64 pairwise order as the C17 sampler (NumPy BSD-3-Clause
// derivation, third_party/NumPy-LICENSE); CUDA double exp/log may differ in ULPs.
__device__ double sum(const double *a,unsigned n) {
    if(n<8) { double s=-0.0;for(unsigned i=0;i<n;++i)s+=a[i];return s; }
    double lane[8];for(unsigned i=0;i<8;++i)lane[i]=a[i];
    unsigned i=8;for(;i<n-n%8;i+=8)for(unsigned j=0;j<8;++j)lane[j]+=a[i+j];
    double s=((lane[0]+lane[1])+(lane[2]+lane[3]))+((lane[4]+lane[5])+(lane[6]+lane[7]));
    for(;i<n;++i)s+=a[i];return s;
}
__global__ void finish(const candidate *input,const unsigned *errors,unsigned tiles,unsigned candidates,lie_sampling s,
                       unsigned long long position,lie_cuda_sampling_result *out) {
    __shared__ candidate warps[8],selected[LIE_CUDA_SAMPLING_CANDIDATES];__shared__ unsigned bad;
    if(!threadIdx.x)bad=0;__syncthreads();
    for(unsigned i=threadIdx.x;i<tiles;i+=256)if(errors[i])atomicOr(&bad,1u);
    for(unsigned n=0;n<candidates;++n) {
        candidate c={-INFINITY,UINT32_MAX};
        for(unsigned i=threadIdx.x;i<tiles*candidates;i+=256) {
            candidate v=input[i];bool used=false;
            for(unsigned j=0;j<n;++j)used|=selected[j].id==v.id;
            if(!used && better(v,c))c=v;
        }
        c=maximum(c,warps);if(!threadIdx.x)selected[n]=c;__syncthreads();
    }
    if(threadIdx.x)return;
    if(bad || selected[0].value==-INFINITY) { *out={-1,1};return; }
    if(s.temperature<=0) { *out={(int)selected[0].id,0};return; }
    unsigned count=0;while(count<candidates && selected[count].value!=-INFINITY)++count;
    unsigned keep=s.top_k && s.top_k<count?s.top_k:count;
    double values[64],mass[64],temperature=fmax(s.temperature,1e-6);
    for(unsigned i=0;i<keep;++i)values[i]=(double)selected[i].value/temperature;
    if(s.top_p>0 && s.top_p<1) {
        for(unsigned i=0;i<keep;++i)mass[i]=exp(values[i]-values[0]);
        double total=sum(mass,keep),cumulative=0;
        for(unsigned i=0;i<keep;++i) { cumulative+=mass[i]/total;if(cumulative>=s.top_p) { keep=i+1;break; } }
    }
    double best=-INFINITY;unsigned token=selected[0].id;
    for(unsigned i=0;i<keep;++i) {
        double u=uniform(s.seed,position,selected[i].id),score=u==1?INFINITY:values[i]-log(-log(u));
        if(score>best) { best=score;token=selected[i].id; }
    }
    *out={(int)token,0};
}
}
extern "C" lie_status lie_cuda_sampling_enqueue(const lie_cuda_sampling_args *a,lie_error *e) {
    lie_cuda_sampling_sizes sizes;lie_status r=lie_cuda_sampling_validate(a,&sizes,e);if(r!=LIE_OK)return r;
    unsigned top_k=!a->sampling.top_k || a->sampling.top_k>a->vocab?a->vocab:a->sampling.top_k;
    unsigned k=a->sampling.temperature<=0?1:top_k;
    unsigned candidates=a->sampling.temperature<=0 || !a->sampling.top_k?k:
        (top_k+LIE_CUDA_SAMPLING_MARGIN>a->vocab?a->vocab:top_k+LIE_CUDA_SAMPLING_MARGIN);
    auto *c=static_cast<candidate*>(a->scratch.data);
    auto *errors=reinterpret_cast<unsigned*>(c+(size_t)sizes.tiles*LIE_CUDA_SAMPLING_CANDIDATES);
    rows<<<sizes.tiles,256,0,static_cast<cudaStream_t>(a->stream)>>>(static_cast<const __nv_bfloat16*>(a->logits.data),a->vocab,candidates,c,errors);
    cudaError_t ce=cudaGetLastError();
    if(ce==cudaSuccess) {
        finish<<<1,256,0,static_cast<cudaStream_t>(a->stream)>>>(c,errors,sizes.tiles,candidates,a->sampling,a->position,static_cast<lie_cuda_sampling_result*>(a->output.data));
        ce=cudaGetLastError();
    }
    if(ce==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA sampling enqueue failed: %s; drain stream",cudaGetErrorString(ce));
    return LIE_BACKEND_FAILED;
}
