// SPDX-License-Identifier: MIT
#include "cuda_attn_internal.h"
#include "cuda_output_projection.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
namespace {
__global__ void tile_control(lie_cuda_attn_block_args a,unsigned offset,unsigned previous,unsigned finish) {
    unsigned *control=(unsigned*)a.tile_control.data;
    unsigned flags=offset?control[1]:0;
    if(*(const unsigned*)a.prep.status.data)flags|=LIE_ATTN_BLOCK_PREP;
    if(previous) {
        if(*(const unsigned*)a.index.pool_status.data)flags|=LIE_ATTN_BLOCK_INDEX;
        if(*(const unsigned*)a.attention.status.data)flags|=LIE_ATTN_BLOCK_ATTENTION;
        for(unsigned i=0;i<previous;++i)
            if(((const unsigned*)a.index.row_status.data)[i] || ((const unsigned*)a.selection.status.data)[i])flags|=LIE_ATTN_BLOCK_INDEX;
    }
    control[1]=flags;
    if(!finish) {
        unsigned p=*(const unsigned*)a.prep.position.data;
        control[0]=(p<=a.prep.context && offset<=a.prep.context-p)?p+offset:0xffffffffu;
    }
}
__global__ void check(lie_cuda_attn_block_args a,size_t n) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;unsigned flag=0;
    if (i==0) {
        if (*(const unsigned*)a.prep.status.data) flag|=LIE_ATTN_BLOCK_PREP;
        if(a.tile_rows)flag|=((const unsigned*)a.tile_control.data)[1];
        else {
            if (*(const unsigned*)a.index.pool_status.data) flag|=LIE_ATTN_BLOCK_INDEX;
            if (*(const unsigned*)a.attention.status.data) flag|=LIE_ATTN_BLOCK_ATTENTION;
        }
        if (*(const unsigned*)a.gate.status.data) flag|=LIE_ATTN_BLOCK_GATE;
    }
    if (!a.tile_rows && i<a.prep.rows && (((const unsigned*)a.index.row_status.data)[i] || ((const unsigned*)a.selection.status.data)[i])) flag|=LIE_ATTN_BLOCK_INDEX;
    if (i<n && !*(const unsigned*)a.gate.status.data) {
        float v=a.output.output_f32?((const float*)a.output.output.data)[i]:__bfloat162float(((const __nv_bfloat16*)a.output.output.data)[i]);
        if(!isfinite(v))flag|=LIE_ATTN_BLOCK_PROJECTION;
    }
    if (flag) atomicOr((unsigned*)a.status.data,flag);
}
}
extern "C" lie_status lie_cuda_attn_tile_control(const lie_cuda_attn_block_args *a,uint32_t offset,uint32_t previous,uint32_t finish,lie_error *e) {
    tile_control<<<1,1,0,(cudaStream_t)a->prep.stream>>>(*a,offset,previous,finish);
    cudaError_t r=cudaGetLastError();if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA attention tile control: %s; drain stream",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
extern "C" lie_status lie_cuda_attn_block_check(const lie_cuda_attn_block_args *a,lie_error *e) {
    lie_cuda_qmm_sizes s;lie_status status=lie_cuda_output_plan(&a->output,&s,e);if(status!=LIE_OK)return status;
    cudaStream_t stream=(cudaStream_t)a->prep.stream;cudaError_t r=cudaMemsetAsync(a->status.data,0,4,stream);
    if (r==cudaSuccess) { size_t n=s.output_bytes/(a->output.output_f32?4:2);check<<<(n+255)/256,256,0,stream>>>(*a,n);r=cudaGetLastError(); }
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA attention candidate check: %s; drain stream",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
extern "C" lie_status lie_cuda_attn_prefill_dense_reset_enqueue(const lie_cuda_attn_block_args *a,lie_error *e) {
    cudaStream_t stream=(cudaStream_t)a->prep.stream;cudaError_t r=cudaMemsetAsync(a->index.pool_status.data,0,4,stream);
    if(r==cudaSuccess)r=cudaMemsetAsync(a->index.row_status.data,0,(size_t)a->index.rows*4,stream);
    if(r==cudaSuccess)r=cudaMemsetAsync(a->selection.status.data,0,(size_t)a->selection.rows*4,stream);
    if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA dense prefill status initialization: %s; drain stream",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
