// SPDX-License-Identifier: MIT AND BSD-3-Clause AND Apache-2.0
// Private RNG launch/counter and transforms from installed PyTorch CUDA headers
// (DistributionTemplates.h SHA d554022b6e8b61880ca02c7b572d86ef266a649ca044c661384b89bc59bc9c78).
// Retain third_party/PyTorch-HC-RNG-LICENSE. SDK curand is an external dependency.
// GPU byte packing: original TensorFold v0.6.1 qwen4_exp/cuda/qmm.py and
// cuda/kernels/qmm.py at 17c73e189f5e6a5304cda7ea37f086f9c49b4788;
// retain third_party/tensorfold-v061-path/LICENSE and NOTICE.
// Checked C boundary and CUDA translation: Synapse contributors (MIT).
#include "lie/cuda_hc_check_rng.h"
#include <cuda_bf16.h>
#include <curand_kernel.h>
#include <cstdio>
namespace {
template<unsigned KIND> __global__ void __launch_bounds__(256,4)
random_fill(lie_cuda_hc_check_rng_args a) {
    constexpr unsigned U=KIND==LIE_HC_CHECK_WORDS?2:4;
    uint64_t idx=(uint64_t)blockIdx.x*256+threadIdx.x,stride=(uint64_t)gridDim.x*256;
    uint64_t rounded=((a.count+stride*U-1)/(stride*U))*stride*U;
    curandStatePhilox4_32_10_t state;curand_init(a.seed,idx,a.offset,&state);
    for(uint64_t at=idx;at<rounded;at+=stride*U) {
        if constexpr(KIND==LIE_HC_CHECK_WORDS) {
            uint4 v=curand4(&state);
            uint64_t words[2]={((uint64_t)v.x<<32)|v.y,((uint64_t)v.z<<32)|v.w};
            for(unsigned j=0;j<U;++j)if(at+stride*j<a.count) {
                // Original int64 modulo, signed base, then int32 bit-preserving cast.
                uint64_t value=words[j]%UINT64_C(4294967295)+UINT64_C(18446744071562067968);
                ((uint32_t*)a.output.data)[at+stride*j]=(uint32_t)value;
            }
        } else {
            float4 v=curand_normal4(&state);float values[4]={v.x,v.y,v.z,v.w};
            for(unsigned j=0;j<U;++j)if(at+stride*j<a.count) {
                float x=__fadd_rn(__fmul_rn(values[j],1.f),0.f);
                if constexpr(KIND==LIE_HC_CHECK_SCALE_BF16)x=__fadd_rn(__fmul_rn(fabsf(x),.02f),.001f);
                if constexpr(KIND==LIE_HC_CHECK_BIAS_BF16)x=__fmul_rn(x,.02f);
                if constexpr(KIND==LIE_HC_CHECK_NORMAL_F32)((float*)a.output.data)[at+stride*j]=x;
                else ((__nv_bfloat16*)a.output.data)[at+stride*j]=__float2bfloat16_rn(x);
            }
        }
        __syncthreads();
    }
}
__global__ void pack(lie_cuda_hc_check_pack_args a) {
    const uint32_t *raw=(const uint32_t*)a.buffers[LIE_HC_CHECK_RAW_WORDS].data;
    const unsigned offsets[8]={0,8,16,24,1,9,17,25};
    for(unsigned i=blockIdx.x*256+threadIdx.x;i<409600;i+=gridDim.x*256) {
        unsigned tile=i/2560,g=(i/256)%10,row=(i/4)%64,c=i%4;
        ((uint32_t*)a.buffers[LIE_HC_CHECK_TILED_WORDS].data)[i]=raw[(tile*64+row)*40+g*4+c];
        unsigned j=(i/32)%8,lane=i%32,source_row=tile*64+j*8+lane/4,channel=lane%4,value=0;
        for(unsigned p=0;p<8;++p) {
            unsigned k=2*channel+offsets[p];
            value|=((raw[source_row*40+g*4+k/8]>>((k%8)*4))&15u)<<(p*4);
        }
        ((uint32_t*)a.buffers[LIE_HC_CHECK_FRAG_WORDS].data)[i]=value;
        if(i<102400) {
            unsigned group=i/10240,r=i%10240;
            for(unsigned parameter=1;parameter<3;++parameter) {
                unsigned short v=((const unsigned short*)a.buffers[parameter].data)[r*10+group];
                ((unsigned short*)a.buffers[parameter+3].data)[i]=v;
                ((unsigned short*)a.buffers[parameter+6].data)[i]=v;
            }
        }
    }
}
lie_status outcome(lie_error *e,const char *label) {
    cudaError_t c=cudaGetLastError();if(c==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA HC self-check %s failed: %s; drain stream",label,cudaGetErrorString(c));
    return LIE_BACKEND_FAILED;
}
}
extern "C" lie_status lie_cuda_hc_check_rng_enqueue(const lie_cuda_hc_check_rng_args *a,lie_error *e) {
    lie_cuda_hc_check_rng_plan p;lie_status s=lie_cuda_hc_check_rng_validate(a,&p,e);if(s!=LIE_OK)return s;
    cudaStream_t stream=(cudaStream_t)a->stream;
    switch(a->kind) {
    case LIE_HC_CHECK_WORDS:random_fill<LIE_HC_CHECK_WORDS><<<p.blocks,256,0,stream>>>(*a);break;
    case LIE_HC_CHECK_NORMAL_F32:random_fill<LIE_HC_CHECK_NORMAL_F32><<<p.blocks,256,0,stream>>>(*a);break;
    case LIE_HC_CHECK_NORMAL_BF16:random_fill<LIE_HC_CHECK_NORMAL_BF16><<<p.blocks,256,0,stream>>>(*a);break;
    case LIE_HC_CHECK_SCALE_BF16:random_fill<LIE_HC_CHECK_SCALE_BF16><<<p.blocks,256,0,stream>>>(*a);break;
    case LIE_HC_CHECK_BIAS_BF16:random_fill<LIE_HC_CHECK_BIAS_BF16><<<p.blocks,256,0,stream>>>(*a);break;
    }
    return outcome(e,"RNG");
}
extern "C" lie_status lie_cuda_hc_check_pack_enqueue(const lie_cuda_hc_check_pack_args *a,lie_error *e) {
    lie_status s=lie_cuda_hc_check_pack_validate(a,e);if(s!=LIE_OK)return s;
    pack<<<1600,256,0,(cudaStream_t)a->stream>>>(*a);return outcome(e,"packing");
}
