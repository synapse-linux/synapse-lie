// SPDX-License-Identifier: MIT AND Apache-2.0
// TensorFold v0.6.1 nvfp4/linear.py Mx8Linear and Fp8BlockLinear.prefill8:
// materialize [K/group,Npad] BF16 scales from the resident tiled bytes.
#include "lie/cuda_modelopt_prefill8w.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdint>

namespace {
template <bool MX>
__global__ void groups_kernel(const void *__restrict__ source,
    __nv_bfloat16 *__restrict__ output,int npad,int k) {
    constexpr int gs=MX?32:64;
    const uint64_t count=(uint64_t)npad*(k/gs);
    for(uint64_t flat=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
        flat<count;flat+=(uint64_t)gridDim.x*blockDim.x) {
        const int col=(int)(flat%npad),g=(int)(flat/npad);
        const int tile=col/64,lane=col%64,kg=g/(64/gs),part=g%(64/gs);
        float value;
        if constexpr (MX) {
            const uint8_t *bytes=(const uint8_t*)source;
            const uint64_t at=(((uint64_t)tile*(k/64)+kg)*64+lane)*2+part;
            value=ldexpf(1.f,(int)bytes[at]-127);
        } else {
            const float *scales=(const float*)source;
            const uint64_t at=((uint64_t)tile*(k/64)+kg)*64+lane;
            value=scales[at];
        }
        output[flat]=__float2bfloat16_rn(value);
    }
}
}

extern "C" lie_status lie_cuda_modelopt_fp8_groups_enqueue(
    const lie_cuda_modelopt_fp8_groups_args *a,lie_error *e) {
    lie_cuda_modelopt_fp8_groups_sizes z;
    lie_status s=lie_cuda_modelopt_fp8_groups_validate(a,&z,e);
    if(s!=LIE_OK)return s;
    const uint64_t count=z.group_bytes/2;
    const uint64_t blocks=(count+255)/256;
    const unsigned grid=(unsigned)(blocks<65535?blocks:65535);
    if(a->mode==LIE_MODELOPT_FP8_GROUP_MX)
        groups_kernel<true><<<grid,256,0,(cudaStream_t)a->stream>>>(
            a->source.data,(__nv_bfloat16*)a->groups.data,(int)a->npad,(int)a->k);
    else groups_kernel<false><<<grid,256,0,(cudaStream_t)a->stream>>>(
            a->source.data,(__nv_bfloat16*)a->groups.data,(int)a->npad,(int)a->k);
    cudaError_t code=cudaGetLastError();
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),
        "ModelOpt FP8 scale groups failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
