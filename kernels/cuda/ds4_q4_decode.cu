// SPDX-License-Identifier: MIT
#include "lie/cuda_ds4_q4_decode.h"
#include "ds4_spark_q4_decode.cuh"
#include <cstdio>
namespace {
template<unsigned R,bool F,bool G>
void launch(const lie_cuda_ds4_q4_decode_args *a) {
    lie_ds4_spark::matvec_q4<R,F,G><<<(a->n+3u)/4u,128,0,(cudaStream_t)a->stream>>>(
        a->output.data,(const char *)a->weights.data,(const __nv_bfloat16 *)a->x.data,
        a->m,a->k,a->n,(uint64_t)(a->k/32u)*18u,a->input_stride,(const unsigned *)a->guard.data);
}
template<bool F,bool G>
void rows(const lie_cuda_ds4_q4_decode_args *a) {
    if(a->m==1)launch<1,F,G>(a);
    else if(a->m==2)launch<2,F,G>(a);
    else if(a->m<=4)launch<4,F,G>(a);
    else launch<8,F,G>(a);
}
}
extern "C" lie_status lie_cuda_ds4_q4_decode_enqueue(const lie_cuda_ds4_q4_decode_args *a,lie_error *e) {
    lie_cuda_ds4_q4_decode_sizes z;
    lie_status s=lie_cuda_ds4_q4_decode_validate(a,&z,e);if(s!=LIE_OK)return s;
    if(a->output_f32){if(a->guard.data)rows<true,true>(a);else rows<true,false>(a);}
    else {if(a->guard.data)rows<false,true>(a);else rows<false,false>(a);}
    const cudaError_t code=cudaGetLastError();if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"DS4 Q4_0 decode failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
