// SPDX-License-Identifier: MIT
// First-party raw affine4 expansion. Numerical format is documented in WEIGHTS.md.
#include "lie/cuda_affine4.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
__global__ void expand(const unsigned *w,const __nv_bfloat16 *s,const __nv_bfloat16 *b,__nv_bfloat16 *out,size_t n) {
    size_t i=(size_t)blockIdx.x*256+threadIdx.x;if (i>=n) return;
    unsigned q=(w[i/8]>>(4*(i%8)))&15;
    out[i]=__float2bfloat16_rn(__fmaf_rn((float)q,__bfloat162float(s[i/32]),__bfloat162float(b[i/32])));
}
extern "C" lie_status lie_cuda_affine4_expand_enqueue(const lie_cuda_affine4_expand_args *a,lie_error *e) {
    lie_cuda_affine4_expand_sizes sizes;lie_status s=lie_cuda_affine4_expand_validate(a,&sizes,e);if (s!=LIE_OK) return s;
    size_t n=(size_t)a->rows*a->columns;
    expand<<<(n+255)/256,256,0,(cudaStream_t)a->stream>>>((const unsigned*)a->words.data,(const __nv_bfloat16*)a->scales.data,(const __nv_bfloat16*)a->biases.data,(__nv_bfloat16*)a->output.data,n);
    cudaError_t r=cudaGetLastError();if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA affine4 expansion failed: %s; drain stream",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
