// SPDX-License-Identifier: MIT
// Independent FP64 GPU accumulation over raw MLX weights, test-only.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
static __device__ float b16(const unsigned char *p) { return __uint_as_float((unsigned)(p[0]|(p[1]<<8))<<16); }
static __global__ void envelope(const unsigned char *w,const __nv_bfloat16 *x,unsigned rows,unsigned n,unsigned k,
                                unsigned stride,unsigned prefill,unsigned parts,double2 *out) {
    size_t at=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if (at>=(size_t)rows*n) return;
    unsigned row=at/n,col=at%n;double total=0,magnitude=0;
    unsigned slice=blockIdx.y,width=k/parts;
    for (unsigned c=slice*width;c<(slice+1)*width;++c) {
        size_t parameter=((size_t)col*(k/32)+c/32)*2;
        float s=b16(w+(size_t)n*k/2+parameter),b=b16(w+(size_t)n*(k/2+k/16)+parameter);
        unsigned byte=w[(size_t)col*(k/2)+c/2],q=(byte>>(4*(c%2)))&15;
        double v=__bfloat162float(x[(size_t)row*stride+c]);
        if (prefill) {
            double deq=__bfloat162float(__float2bfloat16_rn(__fmaf_rn((float)q,s,b)));
            double product=v*deq;total+=product;magnitude+=fabs(product);
        } else {
            double qs=(double)q*s;total+=v*(qs+(double)b);
            magnitude+=fabs(v*qs)+fabs(v*(double)b);
        }
    }
    // BF16 products in PP are exact in F32. TG additionally has grouped dot,
    // scaled dot/bias sums and split-K additions; 2K+8(K/32)+8 bounds this path.
    double nu=(prefill?(double)width:2.0*width+8.0*(width/32)+8.0)*0x1p-24;
    out[(size_t)slice*rows*n+at]=make_double2(total,nu/(1-nu)*magnitude+0x1p-120);
}
extern "C" cudaError_t lie_test_qmm_envelope(const void *raw,const void *x,unsigned rows,unsigned n,unsigned k,
                                            unsigned stride,unsigned prefill,void *out,cudaStream_t stream) {
    size_t count=(size_t)rows*n;
    envelope<<<(count+127)/128,128,0,stream>>>((const unsigned char*)raw,(const __nv_bfloat16*)x,rows,n,k,stride,prefill,1,(double2*)out);
    return cudaGetLastError();
}
extern "C" cudaError_t lie_test_qmm_partial_envelope(const void *raw,const void *x,unsigned rows,unsigned n,unsigned k,
                                                    unsigned parts,void *out,cudaStream_t stream) {
    size_t count=(size_t)rows*n;
    envelope<<<dim3((count+127)/128,parts),128,0,stream>>>((const unsigned char*)raw,(const __nv_bfloat16*)x,rows,n,k,k,0,parts,(double2*)out);
    return cudaGetLastError();
}
