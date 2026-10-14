// SPDX-License-Identifier: MIT
// Independent scalar GPU expansion, byte-wise nibble decoding and FP64 sum.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
namespace {
__global__ void reference(const unsigned char *p,unsigned rows,unsigned cols,__nv_bfloat16 *out) {
    unsigned row=blockIdx.x;if (row>=rows || threadIdx.x) return;
    size_t n=(size_t)rows*cols;
    const __nv_bfloat16 *scale=(const __nv_bfloat16*)(p+n/2),*bias=scale+n/32;
    for (unsigned c=0;c<cols;++c) {
        size_t i=(size_t)row*cols+c;unsigned q=(p[i/2]>>(4*(i%2)))&15;
        double v=(double)q*__bfloat162float(scale[i/32])+__bfloat162float(bias[i/32]);
        out[i]=__float2bfloat16_rn(__double2float_rn(v));
    }
}
}
extern "C" cudaError_t lie_test_affine4_expand(const void *raw,unsigned rows,unsigned cols,void *out,cudaStream_t stream) {
    reference<<<rows,1,0,stream>>>((const unsigned char*)raw,rows,cols,(__nv_bfloat16*)out);return cudaGetLastError();
}
