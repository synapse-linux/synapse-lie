// SPDX-License-Identifier: MIT AND Apache-2.0
// Q8_0 adapter for TensorFold qmm_prefill8w's E4M3 weight layout.
#include "lie/cuda_modelopt_prefill8w.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdio>

namespace {
__global__ void __launch_bounds__(256) q8_0_stage_fp8(
    const uint8_t *__restrict__ source,uint8_t *__restrict__ output,
    __nv_bfloat16 *__restrict__ group_scale,uint32_t n,uint32_t npad,
    uint32_t k) {
    constexpr int offsets[8]={0,8,16,24,1,9,17,25};
    constexpr int slots[8]={0,4,1,5,2,6,3,7};
    const uint32_t tile=blockIdx.x,g=blockIdx.y;
    const uint32_t warp=threadIdx.x>>5u,lane=threadIdx.x&31u;
    const uint32_t col=tile*64u+warp*8u+(lane>>2u),sub=lane&3u;
    float value[2][8];
    float top=0.f;
    if(col<n) {
        const uint64_t row=(uint64_t)col*(k/32u)*34u;
        #pragma unroll
        for(unsigned half=0;half<2;++half) {
            const uint8_t *block=source+row+(uint64_t)(g*2u+half)*34u;
            const float scale=__half2float(*reinterpret_cast<const __half*>(block));
            #pragma unroll
            for(unsigned p=0;p<8;++p) {
                const int input_k=(int)(2u*sub)+(int)offsets[p];
                const int8_t q=*reinterpret_cast<const int8_t*>(block+2+input_k);
                value[half][p]=(float)q*scale;
                top=fmaxf(top,fabsf(value[half][p]));
            }
        }
    } else {
        #pragma unroll
        for(unsigned h=0;h<2;++h)
            #pragma unroll
            for(unsigned p=0;p<8;++p)value[h][p]=0.f;
    }
    top=fmaxf(top,__shfl_xor_sync(0xffffffffu,top,1));
    top=fmaxf(top,__shfl_xor_sync(0xffffffffu,top,2));
    const __nv_bfloat16 encoded_scale=__float2bfloat16_ru(top>0.f?top/448.f:1.f);
    const float scale=__bfloat162float(encoded_scale);
    if(sub==0)group_scale[(uint64_t)g*npad+col]=encoded_scale;

    const uint64_t base=((uint64_t)tile*(k/64u)+g)*4096u+
        ((uint64_t)warp*32u+lane)*16u;
    #pragma unroll
    for(unsigned h=0;h<2;++h)
        #pragma unroll
        for(unsigned r=0;r<2;++r)
            #pragma unroll
            for(unsigned i=0;i<4;++i) {
                const unsigned p=(unsigned)slots[r*4u+i];
                output[base+h*8u+r*4u+i]=__nv_cvt_float_to_fp8(
                    value[h][p]/scale,__NV_SATFINITE,__NV_E4M3);
            }
}
}

extern "C" lie_status lie_cuda_q8_0_stage_fp8_enqueue(
    const lie_cuda_q8_0_stage_fp8_args *a,lie_error *e) {
    lie_cuda_q8_0_stage_fp8_sizes z;
    lie_status s=lie_cuda_q8_0_stage_fp8_validate(a,&z,e);
    if(s!=LIE_OK)return s;
    const dim3 grid(a->npad/64u,a->k/64u);
    q8_0_stage_fp8<<<grid,256,0,(cudaStream_t)a->stream>>>(
        (const uint8_t*)a->q8_0.data,(uint8_t*)a->fp8.data,
        (__nv_bfloat16*)a->group_scale.data,a->n,a->npad,a->k);
    const cudaError_t code=cudaGetLastError();
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),
        "Q8_0 to FP8 weight staging failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
