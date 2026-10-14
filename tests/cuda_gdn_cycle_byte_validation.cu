/* SPDX-License-Identifier: MIT */
/* Diagnostic only: opaque whole-byte equality on the borrowed stream.
 * No floating arithmetic, per-field allocation, shared reduction or model body. */
#include <cuda_runtime.h>
#include <stdint.h>

static __global__ void compare_bytes(const unsigned char *a,const unsigned char *b,
                                    uint64_t bytes,unsigned int *status) {
    const uint64_t step=(uint64_t)gridDim.x*blockDim.x;
    for(uint64_t i=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;i<bytes;i+=step)
        if(a[i]!=b[i])atomicOr(status,1u);
}

extern "C" int lie_probe_compare_bytes(const void *a,const void *b,uint64_t bytes,
                                      void *status,void *borrowed_stream) {
    if(!a || !b || !bytes || bytes>UINT64_MAX-65536u || !status || !borrowed_stream ||
       borrowed_stream==(void *)cudaStreamLegacy || borrowed_stream==(void *)cudaStreamPerThread)
        return (int)cudaErrorInvalidValue;
    /* A fixed upper grid bound limits sanitizer metadata without limiting
     * any byte range: every thread traverses its complete strided partition. */
    unsigned int blocks=(unsigned int)((bytes-1u)/256u+1u);
    if((bytes-1u)/256u+1u>256u)blocks=256u;
    compare_bytes<<<blocks,256,0,(cudaStream_t)borrowed_stream>>>(
        (const unsigned char *)a,(const unsigned char *)b,bytes,(unsigned int *)status);
    return (int)cudaGetLastError();
}
