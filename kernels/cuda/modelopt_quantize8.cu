// SPDX-License-Identifier: MIT AND Apache-2.0
// CUDA translation of TensorFold v0.6.1 cuda/kernels/qmm.py::_quantize_rows,
// pin 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Only outputs consumed
// by qmm_prefill8w are materialized: E4M3 fragment bytes and F32 row scale.
#include "lie/cuda_modelopt_prefill8w.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdio>

namespace {
__global__ void __launch_bounds__(128) quantize_rows(
    const __nv_bfloat16 *__restrict__ input,uint8_t *__restrict__ x8,
    float *__restrict__ row_scale,int m,int k,int stride) {
    const int row=blockIdx.x,thread=threadIdx.x;
    if(row>=m)return;
    const __nv_bfloat16 *x=input+(size_t)row*stride;
    float top=0.f;
    for(int col=thread;col<k;col+=128)
        top=fmaxf(top,fabsf(__bfloat162float(x[col])));
    for(int offset=16;offset;offset>>=1)
        top=fmaxf(top,__shfl_down_sync(0xffffffffu,top,offset));
    __shared__ float warp_top[4];
    if((thread&31)==0)warp_top[thread>>5]=top;
    __syncthreads();
    if(thread<32) {
        top=thread<4?warp_top[thread]:0.f;
        for(int offset=16;offset;offset>>=1)
            top=fmaxf(top,__shfl_down_sync(0xffffffffu,top,offset));
        if(thread==0)warp_top[0]=top>0.f?__fdiv_rn(top,448.f):1.f;
    }
    __syncthreads();
    const float scale=warp_top[0];
    if(thread==0)row_scale[row]=scale;
    uint8_t *out=x8+(size_t)row*k;
    for(int col=thread;col<k;col+=128) {
        const int j=col&3;
        const int src=(col&~31)+((col&31)>>4)*16+((col&15)>>2)*2+
                      (j&1)+(j>>1)*8;
        const float value=__bfloat162float(x[src]);
        out[col]=__nv_cvt_float_to_fp8(__fdiv_rn(value,scale),__NV_SATFINITE,__NV_E4M3);
    }
}
}

extern "C" lie_status lie_cuda_modelopt_quantize8_enqueue(
    const lie_cuda_modelopt_quantize8_args *a,lie_error *e) {
    lie_cuda_modelopt_quantize8_sizes z;
    lie_status s=lie_cuda_modelopt_quantize8_validate(a,&z,e);
    if(s!=LIE_OK)return s;
    quantize_rows<<<a->m,128,0,(cudaStream_t)a->stream>>>(
        (const __nv_bfloat16*)a->input.data,(uint8_t*)a->x8.data,
        (float*)a->row_scale.data,(int)a->m,(int)a->k,(int)a->input_stride);
    cudaError_t code=cudaGetLastError();
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),
        "ModelOpt FP8 row quantization failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
