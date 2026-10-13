// SPDX-License-Identifier: MIT
// C ABI/loan adapter for the DS4 Spark HC decode kernel; see ds4_spark_decode.cuh.
#include "cuda_qwen4exp_hc_readout_internal.h"
#include "ds4_spark_decode.cuh"
#include <cstdio>

extern "C" lie_status lie_cuda_qwen4exp_hc_ds4_upmix_kernel(
    const lie_cuda_qwen4exp_hc_readout_args *a, lie_error *e) {
    if (!a || a->rows != 1u ||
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
