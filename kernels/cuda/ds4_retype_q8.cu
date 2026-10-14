// SPDX-License-Identifier: MIT
// Algorithm: matrixfede/ds4 31a4f814 gguf-tools/qwen4_graft_shared.py
// ::quantize_q8_0, used by qwen4_retype_dense.py --hc-q8.
// Retain third_party/ds4-spark-top5/LICENSE. CUDA staging adaptation by LIE.
#include "lie/cuda_ds4_retype_q8.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
namespace {
__global__ void retype(const __half *source,unsigned char *output,
    unsigned *fault,uint64_t blocks) {
    const unsigned lane=threadIdx.x&31u;
    const uint64_t first=(uint64_t)blockIdx.x*8u+(threadIdx.x>>5u);
    for(uint64_t b=first;b<blocks;b+=(uint64_t)gridDim.x*8u) {
        const float x=__half2float(source[b*32u+lane]);
        if(__any_sync(0xffffffffu,!isfinite(x))) {
            if(lane==0)atomicOr(fault,1u);
            continue;
        }
        float top=fabsf(x);
        #pragma unroll
        for(unsigned delta=16;delta;delta>>=1u)
            top=fmaxf(top,__shfl_xor_sync(0xffffffffu,top,delta));
        const float d=__fdiv_rn(top,127.f);
        const float inv=d==0.f?0.f:__fdiv_rn(1.f,d);
        const float v=__fmul_rn(x,inv);
        const int q=(int)floorf(__fadd_rn(fabsf(v),.5f));
        unsigned char *dst=output+b*34u;
        if(lane==0)*reinterpret_cast<__half *>(dst)=__float2half_rn(d);
        reinterpret_cast<signed char *>(dst+2u)[lane]=(signed char)(v<0.f?-q:q);
    }
}
}
extern "C" lie_status lie_cuda_ds4_retype_q8_enqueue(
    const lie_cuda_ds4_retype_q8_args *a,lie_error *e) {
    lie_cuda_ds4_retype_q8_sizes z;
    lie_status s=lie_cuda_ds4_retype_q8_validate(a,&z,e);if(s!=LIE_OK)return s;
    const uint64_t grid=(z.blocks+7u)/8u;
    retype<<<(unsigned)(grid>65535u?65535u:grid),256,0,(cudaStream_t)a->stream>>>(
        (const __half *)a->f16.data,(unsigned char *)a->q8.data,
        (unsigned *)a->fault.data,z.blocks);
    const cudaError_t code=cudaGetLastError();
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"DS4 F16 to Q8 staging failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
