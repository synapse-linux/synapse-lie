/* SPDX-License-Identifier: MIT */
/* Bit copies and LIE fault propagation; no replacement model arithmetic. */
#include "lie/cuda_qmm.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdio.h>
namespace {
__global__ void fill(void *p,unsigned long long value,unsigned width) {
    if(width==8)*static_cast<unsigned long long *>(p)=value;
    else *static_cast<unsigned *>(p)=static_cast<unsigned>(value);
}
__global__ void sticky(unsigned *dst,const unsigned *src,unsigned n) {
    unsigned v=0;for(unsigned i=threadIdx.x;i<n;i+=blockDim.x)v|=src[i];
    if(v)atomicOr(dst,v);
}
__global__ void select_rows(const unsigned short *src,unsigned short *dst,const int *ids,unsigned rows,unsigned width) {
    const size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<(size_t)rows*width)dst[i]=src[(size_t)ids[i/width]*width+i%width];
}
struct finite_fields {const void *data[16];size_t elements[16];unsigned bf16[16],count;};
__global__ void finite_check(finite_fields f,unsigned *status) {
    if(*status)return;
    const size_t at=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    for(unsigned j=0;j<f.count;++j)if(at<f.elements[j]) {
        float v=f.bf16[j]?__bfloat162float(((const __nv_bfloat16 *)f.data[j])[at]):((const float *)f.data[j])[at];
        if(!isfinite(v))atomicOr(status,0x80000000u);
    }
}
lie_status result(lie_error *e) {
    cudaError_t ce=cudaGetLastError();if(ce==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(ce));return LIE_BACKEND_FAILED;
}
}
extern "C" lie_status lie_qcol_fill(lie_cuda_span p,uint64_t value,uint32_t width,void *stream,lie_error *e) {
    if(!stream || !p.data || (width!=4 && width!=8) || p.bytes<width || (uintptr_t)p.data%width)return LIE_INVALID;
    fill<<<1,1,0,(cudaStream_t)stream>>>(p.data,value,width);return result(e);
}
extern "C" lie_status lie_qcol_sticky(lie_cuda_span dst,lie_cuda_span src,uint32_t n,void *stream,lie_error *e) {
    if(!stream || !n || !dst.data || !src.data || dst.bytes<4 || src.bytes<(uint64_t)n*4 || dst.data==src.data)return LIE_INVALID;
    sticky<<<1,128,0,(cudaStream_t)stream>>>((unsigned *)dst.data,(const unsigned *)src.data,n);return result(e);
}
extern "C" lie_status lie_qcol_select(lie_cuda_span src,lie_cuda_span dst,lie_cuda_span ids,uint32_t rows,uint32_t width,void *stream,lie_error *e) {
    if(!stream || !rows || !width || !src.data || !dst.data || !ids.data || dst.bytes<(uint64_t)rows*width*2 || ids.bytes<(uint64_t)rows*4 || src.data==dst.data)return LIE_INVALID;
    select_rows<<<(unsigned)(((uint64_t)rows*width+255)/256),256,0,(cudaStream_t)stream>>>((const unsigned short *)src.data,(unsigned short *)dst.data,(const int *)ids.data,rows,width);
    return result(e);
}
extern "C" lie_status lie_qcol_finite(const lie_cuda_span *spans,const uint32_t *bf16,uint32_t count,lie_cuda_span status,void *stream,lie_error *e) {
    if(!stream || !spans || !bf16 || !count || count>16 || !status.data || status.bytes<4)return LIE_INVALID;
    finite_fields f={};f.count=count;size_t n=0;
    for(unsigned i=0;i<count;++i) {
        if(!spans[i].data || !spans[i].bytes || bf16[i]>1 || spans[i].bytes%(bf16[i]?2:4))return LIE_INVALID;
        f.data[i]=spans[i].data;f.elements[i]=spans[i].bytes/(bf16[i]?2:4);f.bf16[i]=bf16[i];if(f.elements[i]>n)n=f.elements[i];
    }
    finite_check<<<(unsigned)((n+255)/256),256,0,(cudaStream_t)stream>>>(f,(unsigned *)status.data);return result(e);
}
