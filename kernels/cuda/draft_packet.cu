/* SPDX-License-Identifier: MIT */
/* Elementwise typed copies for TensorFold17c73e18 MultiDecoder._picks:
 * optional BF16 indexing, BF16->F32, I64->F32, cat, declared LIE status suffix.
 * Reductions and top-k belong to their independently attributed operators. */
#include "cuda_draft_packet_internal.h"
#include <cuda_runtime.h>
#include <cstdio>
namespace {
struct Filter {uint32_t rows,columns,selected[16];const uint16_t *input;uint16_t *output;const uint32_t *guard;};
__global__ void filter(Filter a) {
    if(*a.guard)return;
    uint64_t at=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x,n=(uint64_t)a.rows*a.columns;
    if(at<n)a.output[at]=a.input[(uint64_t)a.selected[at/a.columns]*a.columns+at%a.columns];
}
__global__ void f32(const uint16_t *input,float *output,uint64_t n,const uint32_t *guard) {
    if(*guard)return;uint64_t at=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(at<n)output[at]=__uint_as_float((uint32_t)input[at]<<16);
}
__global__ void index_f32(const int64_t *input,float *output,uint64_t n,const uint32_t *guard) {
    if(*guard)return;uint64_t at=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(at<n)output[at]=__ll2float_rn(input[at]);
}
struct Cat {uint32_t rows,k;const uint32_t *values,*indices,*maximum,*column,*lse,*guard;uint32_t *out;};
__global__ void cat(Cat a) {
    if(*a.guard)return;uint64_t at=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x,stride=(uint64_t)a.k*2+3;
    if(at<(uint64_t)a.rows*stride) {uint64_t row=at/stride,j=at%stride;
        a.out[at]=j<a.k?a.values[row*a.k+j]:j<2*a.k?a.indices[row*a.k+j-a.k]:
            j==2*a.k?a.maximum[row]:j==2*a.k+1?a.column[row]:a.lse[row];
    }
}
__global__ void status(uint32_t *out,const uint32_t *guard) {*out=*guard;}
}
extern "C" lie_status lie_cuda_draft_packet_launch(uint32_t op,const lie_cuda_draft_packet_launch_args *a,lie_error *e) {
    const auto &z=a->layout;auto *base=(unsigned char *)a->arena.data;auto *guard=(const uint32_t *)a->guard.data;
    cudaStream_t stream=(cudaStream_t)a->stream;uint64_t n=(uint64_t)z.rows*z.columns;
    switch(op) {
    case LIE_PACKET_FILTER: {
        Filter args={z.rows,z.columns,{},(const uint16_t *)a->source.data,(uint16_t *)(base+z.bf16_offset),guard};
        for(uint32_t i=0;i<z.rows;++i)args.selected[i]=a->selected[i];
        filter<<<(unsigned)((n+255)/256),256,0,stream>>>(args);break;
    }
    case LIE_PACKET_F32:
        f32<<<(unsigned)((n+255)/256),256,0,stream>>>(z.rows==a->source_rows?(const uint16_t *)a->source.data:(const uint16_t *)(base+z.bf16_offset),(float *)(base+z.f32_offset),n,guard);break;
    case LIE_PACKET_INDEX_F32:
        n=(uint64_t)z.rows*z.k;index_f32<<<(unsigned)((n+255)/256),256,0,stream>>>((const int64_t *)(base+z.indices_offset),(float *)(base+z.index_f32_offset),n,guard);break;
    case LIE_PACKET_COLUMN_F32:
        index_f32<<<1,256,0,stream>>>((const int64_t *)(base+z.column_offset),(float *)(base+z.column_f32_offset),z.rows,guard);break;
    case LIE_PACKET_CAT: {
        Cat args={z.rows,z.k,(const uint32_t *)(base+z.values_offset),(const uint32_t *)(base+z.index_f32_offset),
            (const uint32_t *)(base+z.maximum_offset),(const uint32_t *)(base+z.column_f32_offset),
            (const uint32_t *)(base+z.lse_offset),guard,(uint32_t *)(base+z.packet_offset)};
        n=z.packet_bytes/4;cat<<<(unsigned)((n+255)/256),256,0,stream>>>(args);break;
    }
    case LIE_PACKET_STATUS:status<<<1,1,0,stream>>>((uint32_t *)(base+z.packet_offset+z.packet_bytes),guard);break;
    default:if(e)std::snprintf(e->message,sizeof(e->message),"Invalid draft packet operation");return LIE_INVALID;
    }
    cudaError_t r=cudaGetLastError();if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
