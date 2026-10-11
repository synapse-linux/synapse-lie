// SPDX-License-Identifier: MIT
// Direct Q8_0 decode/prefill matmul. Q8 block bytes remain in source layout.
#include "lie/cuda_q8_0_mm.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

namespace {
template<int ROWS_PER_CTA,bool OUTPUT_F32,bool GUARDED>
__global__ void q8_0_mm(const __nv_bfloat16 *__restrict__ x,
                        const uint8_t *__restrict__ weights,
                        void *__restrict__ output,
                        uint32_t m,uint32_t n,uint32_t k,uint32_t x_stride,
                        const unsigned *__restrict__ upstream) {
    if constexpr(GUARDED)if(*upstream)return;
    const uint32_t lane=threadIdx.x&31u;
    const uint32_t warp=threadIdx.x>>5u;
    const uint32_t n0=blockIdx.x*4u+warp;
    const uint32_t m0=blockIdx.y*ROWS_PER_CTA;
    const bool valid_n=n0<n;
    float accum[ROWS_PER_CTA]={};
    if(valid_n) {
        const uint64_t row_bytes=(uint64_t)(k/32u)*34u;
        const uint8_t *row=weights+(uint64_t)n0*row_bytes;
        for(uint32_t group=0;group<k/32u;++group) {
            const uint8_t *block=row+(uint64_t)group*34u;
            const float scale=__half2float(*reinterpret_cast<const __half*>(block));
            const int8_t q=reinterpret_cast<const int8_t*>(block+2u)[lane];
            const float w=(float)q*scale;
            const uint32_t col=group*32u+lane;
#pragma unroll
            for(uint32_t t=0;t<ROWS_PER_CTA;++t) {
                const uint32_t mr=m0+t;
                if(mr<m) {
                    const float xv=__bfloat162float(x[(uint64_t)mr*x_stride+col]);
                    accum[t]=fmaf(xv,w,accum[t]);
                }
            }
        }
    }
#pragma unroll
    for(uint32_t t=0;t<ROWS_PER_CTA;++t) {
        for(int offset=16;offset;offset>>=1)
            accum[t]+=__shfl_down_sync(0xffffffffu,accum[t],offset);
    }
    if(lane==0 && valid_n) {
#pragma unroll
        for(uint32_t t=0;t<ROWS_PER_CTA;++t) {
            const uint32_t mr=m0+t;
            if(mr<m) {
                const size_t at=(size_t)mr*n+n0;
                if constexpr(OUTPUT_F32)static_cast<float*>(output)[at]=accum[t];
                else static_cast<__nv_bfloat16*>(output)[at]=__float2bfloat16_rn(accum[t]);
            }
        }
    }
}

static lie_status cuda_result(cudaError_t result,lie_error *e) {
    if(result==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"Q8_0 matmul enqueue failed: %s",cudaGetErrorString(result));
    return LIE_BACKEND_FAILED;
}
}

template<bool OUTPUT_F32,bool GUARDED>
static lie_status enqueue(const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_q8_0_mm_sizes sizes;
    lie_status status=GUARDED?lie_cuda_q8_0_mm_guard_validate(a,guard,&sizes,e):
        lie_cuda_q8_0_mm_validate(a,&sizes,e);
    if(status!=LIE_OK)return status;
    const dim3 grid(sizes.grid_n,sizes.grid_m);
    if(sizes.rows_per_cta==16u)
        q8_0_mm<16,OUTPUT_F32,GUARDED><<<grid,128,0,static_cast<cudaStream_t>(a->stream)>>>(
            static_cast<const __nv_bfloat16*>(a->x.data),
            static_cast<const uint8_t*>(a->weights.data),a->output.data,
            a->m,a->n,a->k,a->input_stride,
            GUARDED?static_cast<const unsigned*>(guard.data):nullptr);
    else
        q8_0_mm<4,OUTPUT_F32,GUARDED><<<grid,128,0,static_cast<cudaStream_t>(a->stream)>>>(
            static_cast<const __nv_bfloat16*>(a->x.data),
            static_cast<const uint8_t*>(a->weights.data),a->output.data,
            a->m,a->n,a->k,a->input_stride,
            GUARDED?static_cast<const unsigned*>(guard.data):nullptr);
    return cuda_result(cudaGetLastError(),e);
}

extern "C" lie_status lie_cuda_q8_0_mm_enqueue(const lie_cuda_q8_0_mm_args *a,lie_error *e) {
    if(!a)return LIE_INVALID;
    return a->output_f32?enqueue<true,false>(a,{0},e):enqueue<false,false>(a,{0},e);
}
extern "C" lie_status lie_cuda_q8_0_mm_guarded_enqueue(const lie_cuda_q8_0_mm_args *a,
    lie_cuda_span guard,lie_error *e) {
    if(!a)return LIE_INVALID;
    return a->output_f32?enqueue<true,true>(a,guard,e):enqueue<false,true>(a,guard,e);
}
