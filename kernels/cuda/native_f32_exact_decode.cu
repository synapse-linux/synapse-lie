// SPDX-License-Identifier: MIT
// Adapted from matrixfede/ds4@31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e,
// ds4_qwen4_cuda.cuh::dot/matvec and LIE ds4_spark_native_decode.cuh.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
// Only storage width changes. Original FP32 values, lane/FMA order, XOR
// reduction, four-warps-per-CTA and both output rounding contracts remain.
#include "cuda_native_f32_decode.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
namespace lie_native_f32_exact_decode {
template<bool F32>
__global__ void kernel(void *out,const uint16_t *weights,const __nv_bfloat16 *x,
    unsigned k,unsigned n) {
    const unsigned row=blockIdx.x*4u+threadIdx.x/32u,lane=threadIdx.x&31u;
    if(row>=n)return;
    const uint16_t *w=weights+(uint64_t)row*k;
    float a=0.f;
    for(unsigned i=lane;i<k;i+=32u) {
        const float value=__uint_as_float((unsigned)w[i]<<16u);
        a+=value*__bfloat162float(x[i]);
    }
    for(int d=16;d;d>>=1)a+=__shfl_xor_sync(0xffffffffu,a,d);
    if(!lane) {
        if constexpr(F32)static_cast<float *>(out)[row]=a;
        else static_cast<__nv_bfloat16 *>(out)[row]=__float2bfloat16_rn(a);
    }
}
}
extern "C" uint32_t lie_cuda_native_f32_exact_policy(void) {return lie_native_f32_decode_enabled();}
extern "C" lie_status lie_cuda_native_f32_exact_enqueue_validated(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_cuda_span compact,lie_error *e) {
    if(!lie_native_f32_decode_shape(a))return LIE_UNSUPPORTED;
    const cudaStream_t stream=static_cast<cudaStream_t>(a->stream);
    if(a->output_f32)lie_native_f32_exact_decode::kernel<true><<<a->n/4u,128u,0,stream>>>(
        a->output.data,static_cast<const uint16_t *>(compact.data),
        static_cast<const __nv_bfloat16 *>(a->x.data),a->k,a->n);
    else lie_native_f32_exact_decode::kernel<false><<<a->n/4u,128u,0,stream>>>(
        a->output.data,static_cast<const uint16_t *>(compact.data),
        static_cast<const __nv_bfloat16 *>(a->x.data),a->k,a->n);
    const cudaError_t code=cudaGetLastError();
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
