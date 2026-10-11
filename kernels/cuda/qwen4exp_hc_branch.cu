/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 qwen/flash_next/v1/hc.py::write_back, single branch. */
#include "cuda_qwen4exp_hc_branch_internal.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>

namespace {
using B=__nv_bfloat16;
constexpr unsigned HIDDEN=2560u,STREAMS=4u,CHUNKS=HIDDEN/256u,TILES=HIDDEN/512u;
__device__ __forceinline__ B round_bf16(float value) { return __float2bfloat16_rn(value); }
__device__ __forceinline__ float as_float(B value) { return __bfloat162float(value); }

__global__ void single_branch_writeback(lie_cuda_qwen4exp_hc_branch_args a) {
    const unsigned row=blockIdx.x,thread=threadIdx.x;
    if(*(const unsigned *)a.fault.data)return;
    const B *branch=(const B *)a.branch.data;
    const B *inject=(const B *)a.inject.data;
    const B *hin=(const B *)a.h.data;
    B *hout=(B *)a.hout.data;
    __shared__ float warp_sums[TILES*4u];
    const unsigned lane=thread&31u,warp=thread>>5u;
    for(unsigned stream=0;stream<STREAMS;++stream) {
        const B gate=inject[(uint64_t)row*STREAMS+stream];
        for(unsigned tile=0;tile<TILES;++tile) {
            const unsigned first=tile*512u+thread*4u;
            float values[4];
            #pragma unroll
            for(unsigned j=0;j<4u;++j) {
                const unsigned d=first+j;
                B result=round_bf16(0.0f);
                if(d<HIDDEN) {
                    const uint64_t offset=((uint64_t)row*STREAMS+stream)*HIDDEN+d;
                    const B product=round_bf16(as_float(branch[(uint64_t)row*HIDDEN+d])*as_float(gate));
                    result=round_bf16(as_float(hin[offset])+as_float(product));
                    hout[offset]=result;
                }
                values[j]=as_float(result);
            }
            float sum=__fmul_rn(values[1],values[1]);
            sum=__fmaf_rn(values[0],values[0],sum);
            sum=__fmaf_rn(values[2],values[2],sum);
            sum=__fmaf_rn(values[3],values[3],sum);
            for(unsigned offset=16u;offset;offset>>=1u)
                sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,offset));
            if(!lane)warp_sums[tile*4u+warp]=sum;
        }
        __syncthreads();
        for(unsigned chunk=thread;chunk<CHUNKS;chunk+=blockDim.x)
            ((float *)a.pss.data)[((uint64_t)row*CHUNKS+chunk)*STREAMS+stream]=
                __fadd_rn(warp_sums[chunk*2u],warp_sums[chunk*2u+1u]);
        __syncthreads();
    }
}
static lie_status backend(cudaError_t s,lie_error *e) {
    if(s==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),
        "Qwen4Exp single-branch HC enqueue failed: %s",cudaGetErrorString(s));
    return LIE_BACKEND_FAILED;
}
}

extern "C" lie_status lie_cuda_qwen4exp_hc_branch_kernel(
    const lie_cuda_qwen4exp_hc_branch_args *a,lie_error *e) {
    single_branch_writeback<<<a->rows,128,0,(cudaStream_t)a->stream>>>(*a);
    return backend(cudaGetLastError(),e);
}
