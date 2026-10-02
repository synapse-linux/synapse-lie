// SPDX-License-Identifier: MIT
// First-party candidate-status check; no state publication or CPU forward.
#include "cuda_linear_internal.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
namespace {
__global__ void check(const int *counts,const float *state,size_t sn,const __nv_bfloat16 *conv,size_t cn,
                       const __nv_bfloat16 *output,size_t on,const float *pss,size_t pn,unsigned *status,const unsigned *guard) {
    if(guard && *guard) { if(!blockIdx.x && !threadIdx.x)*status=LIE_LINEAR_UPSTREAM;return; }
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;unsigned bits=0;
    if (counts[2]) { if (!i) atomicOr(status,(unsigned)LIE_LINEAR_MOE_FAULT);return; }
    if (i<sn && !isfinite(state[i])) bits|=LIE_LINEAR_STATE_NONFINITE;
    if (i<cn && !isfinite(__bfloat162float(conv[i]))) bits|=LIE_LINEAR_CONV_NONFINITE;
    if (i<on && !isfinite(__bfloat162float(output[i]))) bits|=LIE_LINEAR_OUTPUT_NONFINITE;
    if (i<pn && !isfinite(pss[i])) bits|=LIE_LINEAR_PSS_NONFINITE;
    if (bits) atomicOr(status,bits);
}
}
static lie_status checked(const lie_cuda_linear_layer_args *a,lie_cuda_span guard,lie_error *e) {
    const lie_cuda_gdn_args &g=a->gdn.gdn;cudaStream_t stream=(cudaStream_t)g.stream;
    size_t sn=(size_t)g.nv*128*128,cn=(size_t)3*(2*g.nk+g.nv)*128,on=(size_t)a->attention_hc.rows*a->attention_hc.dims*a->attention_hc.streams;
    size_t n=sn>cn?sn:cn;if (on>n) n=on;
    cudaError_t r=cudaMemsetAsync(a->status.data,0,4,stream);
    if (r==cudaSuccess) {
        check<<<(n+255)/256,256,0,stream>>>((const int*)a->moe.plan.counts.data,(const float*)g.buffers[LIE_GDN_STATE_OUT].data,sn,
            (const __nv_bfloat16*)g.buffers[LIE_GDN_CONV_OUT].data,cn,(const __nv_bfloat16*)a->output.data,on,(const float*)a->output_pss.data,on/256,(unsigned*)a->status.data,(const unsigned*)guard.data);
        r=cudaGetLastError();
    }
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA linear-layer status check failed: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}

extern "C" lie_status lie_cuda_linear_check(const lie_cuda_linear_layer_args *a,lie_error *e) { return checked(a,{},e); }
extern "C" lie_status lie_cuda_linear_guard_check(const lie_cuda_linear_layer_args *a,lie_cuda_span guard,lie_error *e) { return checked(a,guard,e); }
