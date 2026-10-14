// SPDX-License-Identifier: MIT
// C ABI/loan adapter for the DS4 Spark HC decode kernel; see ds4_spark_decode.cuh.
#include "cuda_qwen4exp_hc_readout_internal.h"
#include "ds4_spark_decode.cuh"
#include "ds4_spark_native_prefill.cuh"
#include <cstdio>

extern "C" lie_status lie_cuda_qwen4exp_hc_ds4_upmix_kernel(
    const lie_cuda_qwen4exp_hc_readout_args *a, lie_error *e) {
    if (!a || !a->rows || a->rows > 8u ||
        (a->up.type != LIE_GGUF_F16 && a->up.type != LIE_GGUF_Q8_0))
        return LIE_INVALID;
    // The C readout owner validates all loans before calling this continuation.
    using B = __nv_bfloat16;
    const dim3 grid(640u, a->rows);
    if (a->up.type == LIE_GGUF_F16)
        lie_ds4_spark::hc_mix<1><<<grid,128,0,(cudaStream_t)a->stream>>>(
            (B *)a->mixed.data, (const B *)a->normed.data,
            (const B *)a->activations.data, (const char *)a->up.encoded.data,
            2560u,4u,320u,640u,(B *)a->up_output.data);
    else
        lie_ds4_spark::hc_mix<8><<<grid,128,0,(cudaStream_t)a->stream>>>(
            (B *)a->mixed.data, (const B *)a->normed.data,
            (const B *)a->activations.data, (const char *)a->up.encoded.data,
            2560u,4u,320u,340u,(B *)a->up_output.data);
    const cudaError_t s = cudaGetLastError();
    if (s == cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),
        "Qwen4Exp DS4 HC decode upmix failed: %s",cudaGetErrorString(s));
    return LIE_BACKEND_FAILED;
}

// Shared readout contract has already validated the complete HC loan set.
extern "C" lie_status lie_cuda_qwen4exp_hc_ds4_prefill_kernel(
    const lie_cuda_qwen4exp_hc_readout_args *a,lie_error *e) {
    if(!a||a->up.type!=LIE_GGUF_F16||a->mode!=LIE_CUDA_QMM_PREFILL)return LIE_UNSUPPORTED;
    if((uintptr_t)a->up.encoded.data&15u)
        return lie_cuda_qwen4exp_hc_f16_upmix_kernel(a,e);
    const uint64_t count=(uint64_t)a->rows*320u;
    const uint64_t bytes=count*4u+(uint64_t)a->rows*4u;
    if(!a->q8_partials.data||a->q8_partials.bytes<bytes||
       ((uintptr_t)a->q8_partials.data&15u))return LIE_RESOURCE_LIMIT;
    __half *hi=(__half *)a->q8_partials.data,*lo=hi+count;
    float *scales=(float *)(lo+count);
    lie_ds4_spark::pack_half_components<<<a->rows,256,0,(cudaStream_t)a->stream>>>(
        scales,hi,lo,(const __nv_bfloat16 *)a->activations.data,320u,320u);
    cudaError_t packed=cudaGetLastError();
    if(packed!=cudaSuccess) {
        if(e)std::snprintf(e->message,sizeof(e->message),"DS4 HC component pack failed: %s",cudaGetErrorString(packed));
        return LIE_BACKEND_FAILED;
    }
    const dim3 grid(2560u/64u,(a->rows+63u)/64u);
    lie_ds4_spark::dense_f16_components<true><<<grid,256,0,(cudaStream_t)a->stream>>>(
        (__nv_bfloat16 *)a->mixed.data,hi,lo,(const __half *)a->up.encoded.data,
        scales,a->rows,320u,2560u,(const __nv_bfloat16 *)a->normed.data,
        (__nv_bfloat16 *)a->up_output.data);
    const cudaError_t code=cudaGetLastError();
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"DS4 HC prefill failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
