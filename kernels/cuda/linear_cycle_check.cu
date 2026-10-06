// SPDX-License-Identifier: MIT
// Observation only. Does not replace or alter original numerical kernels.
#include "cuda_linear_cycle_internal.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
namespace {
struct field { const void *data;size_t elements;unsigned bf16,bit; };
struct fields { field value[13]; };
__global__ void check(fields f,const int *counts,unsigned *status,const unsigned *guard) {
    if(*guard) {if(!blockIdx.x && !threadIdx.x)*status=LIE_LINEAR_UPSTREAM;return;}
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;unsigned bits=0;
    if(counts[2]){if(!i)atomicOr(status,(unsigned)LIE_LINEAR_MOE_FAULT);return;}
    for(unsigned j=0;j<13;++j)if(i<f.value[j].elements) {
        field x=f.value[j];float v=x.bf16?__bfloat162float(((const __nv_bfloat16 *)x.data)[i]):((const float *)x.data)[i];
        if(!isfinite(v))bits|=x.bit;
    }
    if(bits)atomicOr(status,bits);
}
/* The C1 check above is unchanged. Additional cohort contexts use the sealed
 * DEVICE pointer tables; HOST loan descriptors never reach device code. */
__global__ void check_peers(const unsigned long long *conv,const unsigned long long *state,
    size_t streams,size_t conv_elements,size_t state_elements,const int *counts,
    unsigned *status,const unsigned *guard) {
    if(*guard || counts[2])return;
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;unsigned bits=0;
    if(i<(streams-1)*state_elements) {
        size_t s=1+i/state_elements,j=i%state_elements;
        if(!isfinite(((const float *)(uintptr_t)state[s])[j]))bits|=LIE_LINEAR_STATE_NONFINITE;
    }
    if(i<(streams-1)*conv_elements) {
        size_t s=1+i/conv_elements,j=i%conv_elements;
        if(!isfinite(__bfloat162float(((const __nv_bfloat16 *)(uintptr_t)conv[s])[j])))bits|=LIE_LINEAR_CONV_NONFINITE;
    }
    if(bits)atomicOr(status,bits);
}
}
extern "C" lie_status lie_cuda_linear_cycle_check(const lie_cuda_linear_cycle_args *a,lie_cuda_span guard,lie_error *e) {
    const lie_cuda_gdn_round_args &r=a->round;
    const lie_cuda_span *cs=(const lie_cuda_span *)r.front.conv_loans.data,*rs=(const lie_cuda_span *)r.tree.state_loans.data;
    size_t rows=r.front.rows,nk=r.front.nk,nv=r.front.nv;
    fields f={{{rs[0].data,nv*128*128,0,LIE_LINEAR_STATE_NONFINITE},
        {cs[0].data,3*(2*nk+nv)*128,1,LIE_LINEAR_CONV_NONFINITE},
        {r.front.buffers[LIE_GDN_IO_P].data,rows*((2*nk+2*nv)*128+2*nv),1,LIE_LINEAR_OUTPUT_NONFINITE},
        {r.front.buffers[LIE_GDN_IO_Q].data,rows*nk*128,0,LIE_LINEAR_STATE_NONFINITE},
        {r.front.buffers[LIE_GDN_IO_K].data,rows*nk*128,0,LIE_LINEAR_STATE_NONFINITE},
        {r.front.buffers[LIE_GDN_IO_V].data,rows*nv*128,1,LIE_LINEAR_STATE_NONFINITE},
        {r.front.buffers[LIE_GDN_IO_G].data,rows*nv,0,LIE_LINEAR_STATE_NONFINITE},
        {r.front.buffers[LIE_GDN_IO_BETA].data,rows*nv,0,LIE_LINEAR_STATE_NONFINITE},
        {r.back.buffers[LIE_GDN_IO_Y].data,rows*nv*128,1,LIE_LINEAR_OUTPUT_NONFINITE},
        {r.back.buffers[LIE_GDN_IO_OUT].data,rows*nv*128,1,LIE_LINEAR_OUTPUT_NONFINITE},
        {r.back.buffers[LIE_GDN_IO_XS].data,rows*nv*16/4,0,LIE_LINEAR_PSS_NONFINITE},
        {a->output.data,rows*a->attention_hc.dims*a->attention_hc.streams,1,LIE_LINEAR_OUTPUT_NONFINITE},
        {a->output_pss.data,rows*a->attention_hc.dims*a->attention_hc.streams/256,0,LIE_LINEAR_PSS_NONFINITE}}};
    size_t n=0;for(auto x:f.value)if(x.elements>n)n=x.elements;
    cudaStream_t stream=(cudaStream_t)r.front.stream;
    cudaError_t ce=cudaMemsetAsync(a->status.data,0,4,stream);
    if(ce==cudaSuccess) {
        check<<<(n+255)/256,256,0,stream>>>(f,(const int *)a->moe.plan.counts.data,(unsigned *)a->status.data,(const unsigned *)guard.data);
        ce=cudaGetLastError();
    }
    if(ce==cudaSuccess && r.front.streams>1) {
        size_t states=nv*128*128,convs=3*(2*nk+nv)*128;
        size_t peer_n=(r.front.streams-1)*(states>convs?states:convs);
        check_peers<<<(peer_n+255)/256,256,0,stream>>>(
            (const unsigned long long *)r.front.buffers[LIE_GDN_IO_CONV_TABLE].data,
            (const unsigned long long *)r.tree.buffers[LIE_GDN_TREE_TABLE].data,
            r.front.streams,convs,states,(const int *)a->moe.plan.counts.data,
            (unsigned *)a->status.data,(const unsigned *)guard.data);
        ce=cudaGetLastError();
    }
    if(ce==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA original linear-cycle validation failed: %s; drain stream",cudaGetErrorString(ce));
    return LIE_BACKEND_FAILED;
}
