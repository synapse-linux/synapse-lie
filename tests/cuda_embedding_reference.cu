// SPDX-License-Identifier: MIT
// Independent test-only GPU byte/nibble lookup and FP64 arithmetic.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
namespace {
__device__ double bf(const unsigned char *p) { return (double)__uint_as_float((unsigned)(p[0]|(p[1]<<8))<<16); }
__global__ void lookup(const int *ids,const unsigned char *raw,unsigned rows,unsigned vocab,unsigned dims,unsigned copies,__nv_bfloat16 *out) {
    size_t i=(size_t)blockIdx.x*128+threadIdx.x;if(i>=(size_t)rows*copies*dims)return;
    unsigned row=i/(copies*dims),d=i%dims;size_t at=(size_t)ids[row]*dims+d,param=(at/32)*2;
    unsigned q=(raw[at/2]>>(4*(at%2)))&15;size_t total=(size_t)vocab*dims;
    double x=(double)q*bf(raw+total/2+param)+bf(raw+total/2+total/16+param);
    out[i]=__float2bfloat16_rn(__double2float_rn(x));
}
}
extern "C" cudaError_t lie_test_embedding(const void *ids,const void *raw,unsigned rows,unsigned vocab,unsigned dims,unsigned copies,void *out,cudaStream_t stream) {
    size_t n=(size_t)rows*copies*dims;lookup<<<(n+127)/128,128,0,stream>>>((const int*)ids,(const unsigned char*)raw,rows,vocab,dims,copies,(__nv_bfloat16*)out);return cudaGetLastError();
}
