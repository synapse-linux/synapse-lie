// SPDX-License-Identifier: MIT
// Independent scalar GPU oracle over checkpoint row-major bytes; test-only.
// No CPU forward, fragment helpers, tensor cores or upstream kernel reuse.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
__device__ float read_b16(const unsigned char *p) {
  uint32_t bits=static_cast<uint32_t>(p[0]|(p[1]<<8))<<16;return __uint_as_float(bits);
}
__device__ float round_b16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__global__ void scalar(const unsigned char *raw,const __nv_bfloat16 *x,const int *picks,
                       unsigned pairs,unsigned slots,unsigned n,unsigned k,unsigned stride,unsigned matrices,
                       unsigned prefill,unsigned epi,float limit,void *output) {
  size_t at=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if (at>=static_cast<size_t>(pairs)*n) return;
  unsigned pair=at/n,col=at%n,expert=picks[pair];
  size_t raw_bytes=static_cast<size_t>(n)*(k/2+k/8);
  float acc[2]={0,0};
  for (unsigned matrix=0;matrix<matrices;++matrix) {
    const unsigned char *w=raw+(static_cast<size_t>(expert)*matrices+matrix)*raw_bytes;
    for (unsigned group=0;group<k/32;++group) {
      size_t offset=(static_cast<size_t>(col)*(k/32)+group)*2;
      float scale=read_b16(w+static_cast<size_t>(n)*k/2+offset);
      float bias=read_b16(w+static_cast<size_t>(n)*(k/2+k/16)+offset);
      float sum=0,dot=0;
      for (unsigned i=0;i<32;++i) {
        unsigned c=group*32+i;
        unsigned byte=w[static_cast<size_t>(col)*(k/2)+c/2];float q=(byte>>(4*(c%2)))&15;
        float value=__bfloat162float(x[static_cast<size_t>(epi==2?pair/slots:pair)*stride+c]);
        if (prefill) acc[matrix]=fmaf(value,round_b16(fmaf(q,scale,bias)),acc[matrix]);
        else { sum+=value;dot=fmaf(value,q,dot); }
      }
      if (!prefill) acc[matrix]=fmaf(sum,bias,fmaf(dot,scale,acc[matrix]));
    }
  }
  if (epi==0) static_cast<float*>(output)[at]=acc[0];
  else {
    float value=acc[0];
    if (epi==2) {
      float g=round_b16(acc[0]),u=round_b16(acc[1]);
      if (limit>0) { g=fminf(g,limit);u=fminf(fmaxf(u,-limit),limit); }
      value=round_b16(g/(1.f+expf(-g)))*u;
    }
    static_cast<__nv_bfloat16*>(output)[at]=__float2bfloat16_rn(value);
  }
}
extern "C" cudaError_t lie_test_expert_reference(const void *raw,const void *x,const void *picks,
    unsigned pairs,unsigned slots,unsigned n,unsigned k,unsigned stride,unsigned prefill,unsigned epi,float limit,
    void *out,cudaStream_t stream) {
  size_t elements=static_cast<size_t>(pairs)*n;
  scalar<<<(elements+127)/128,128,0,stream>>>(static_cast<const unsigned char*>(raw),static_cast<const __nv_bfloat16*>(x),
      static_cast<const int*>(picks),pairs,slots,n,k,stride,epi==2?2:1,prefill,epi,limit,out);
  return cudaGetLastError();
}

// BF16 products are exact in FP32; bound any FP32 summation order by gamma_k
// times sum(abs(products)). FP64 independently accumulates the ideal result.
// This avoids an output-ULP criterion failing spuriously at cancellation zeros.
__global__ void down_envelope(const unsigned char *raw,const __nv_bfloat16 *x,const int *picks,
                             unsigned pairs,unsigned n,unsigned k,unsigned stride,double2 *out) {
  size_t at=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if (at>=static_cast<size_t>(pairs)*n) return;
  unsigned pair=at/n,col=at%n,expert=picks[pair];
  size_t raw_bytes=static_cast<size_t>(n)*(k/2+k/8);
  const unsigned char *w=raw+static_cast<size_t>(expert)*raw_bytes;
  double total=0,absolute=0;
  for (unsigned c=0;c<k;++c) {
    size_t offset=(static_cast<size_t>(col)*(k/32)+c/32)*2;
    float scale=read_b16(w+static_cast<size_t>(n)*k/2+offset);
    float bias=read_b16(w+static_cast<size_t>(n)*(k/2+k/16)+offset);
    unsigned byte=w[static_cast<size_t>(col)*(k/2)+c/2];float q=(byte>>(4*(c%2)))&15;
    double weight=round_b16(fmaf(q,scale,bias));
    double input=__bfloat162float(x[static_cast<size_t>(pair)*stride+c]);
    double product=input*weight;total+=product;absolute+=fabs(product);
  }
  double ku=static_cast<double>(k)*0x1p-24;
  out[at]=make_double2(total,ku/(1-ku)*absolute);
}
extern "C" cudaError_t lie_test_expert_down_envelope(const void *raw,const void *x,const void *picks,
    unsigned pairs,unsigned n,unsigned k,unsigned stride,void *out,cudaStream_t stream) {
  size_t elements=static_cast<size_t>(pairs)*n;
  down_envelope<<<(elements+127)/128,128,0,stream>>>(static_cast<const unsigned char*>(raw),
      static_cast<const __nv_bfloat16*>(x),static_cast<const int*>(picks),pairs,n,k,stride,static_cast<double2*>(out));
  return cudaGetLastError();
}
