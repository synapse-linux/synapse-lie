// SPDX-License-Identifier: MIT
// Test-only scalar GPU specification, independent of production reductions.
// Nonlinear stages use double exp/sqrt and conditional production inputs;
// sum oracles use FP64 and a forward-error envelope, never a CPU forward.
#include "lie/cuda_hc.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
namespace {
using B=__nv_bfloat16;
__device__ float val(const void *p,size_t i) { return __bfloat162float(((const B*)p)[i]); }
__device__ float round_bf(double v) { return __bfloat162float(__float2bfloat16_rn((float)v)); }
// Round the independent FP64 blend directly to BF16. An intermediate F32
// conversion can erase a small residual next to a BF16 midpoint, exactly the
// case exercised by the mixed-exponent writeback fixture.
__device__ float blend_round(double v) {
    unsigned long long bits=(unsigned long long)__double_as_longlong(v);
    unsigned sign=(unsigned)(bits>>63)<<15,exponent=(unsigned)((bits>>52)&2047);
    unsigned long long fraction=bits&((1ull<<52)-1);
    unsigned result=sign;
    if(exponent==2047)result|=0x7f80u|(fraction?0x40u:0u);
    else if(exponent) {
        int e=(int)exponent-1023;
        if(e>127)result|=0x7f80u;
        else if(e>=-134) {
            unsigned shift=e>=-126?45u:(unsigned)(-e-81);
            unsigned long long mantissa=fraction|(1ull<<52),half=1ull<<(shift-1);
            unsigned long long rounded=mantissa>>shift,remainder=mantissa&((1ull<<shift)-1);
            rounded+=remainder>half || (remainder==half && (rounded&1));
            result|=e>=-126?(unsigned)(((e+127)<<7)+rounded-128):(unsigned)rounded;
        }
    }
    __nv_bfloat16_raw raw;raw.x=(unsigned short)result;return __bfloat162float(B(raw));
}
__device__ void save(void *p,size_t i,double v) { ((B*)p)[i]=__float2bfloat16_rn((float)v); }
__global__ void wb(lie_cuda_hc_writeback_args a,void *out) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if (i>=(size_t)a.rows*a.streams*a.dims) return;
    unsigned row=i/(a.streams*a.dims),stream=(i/a.dims)%a.streams,d=i%a.dims;size_t at=(size_t)row*a.dims+d;
    float h=val(a.h.data,i),branch=0;
    if (a.mode==1) branch=val(a.branch.data,at);
    if (a.mode==2) for (unsigned k=0;k<a.slots;++k) {
        size_t j=((size_t)row*a.slots+k)*a.dims+d;
        float y=a.y_f32?((const float*)a.y.data)[j]:val(a.y.data,j);
        branch=__fmaf_rn(y,((const float*)a.weights.data)[row*a.slots+k],branch);
    }
    if (a.mode==3) {
        branch=((const float*)a.branch.data)[at];
        for (unsigned k=1;k<a.parts;++k) branch=__fadd_rn(branch,((const float*)a.branch.data)[(size_t)k*a.rows*a.dims+at]);
    }
    // Independent FP64 expression of the original single BF16 branch FMA.
    if (a.mode) h=blend_round((double)h+(double)round_bf(branch)*val(a.inject.data,row*a.streams+stream));
    save(out,i,h);
}
// Scalar GPU specification of the original TensorFold adjacent-four order.
// This uses neither block synchronization nor warp collectives, and consumes
// the independent writeback oracle's BF16 output, not production PSS values.
__global__ void wb_tree(const void *out,float *pss,unsigned rows,unsigned dims,unsigned streams) {
    size_t at=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (at>=(size_t)rows*streams*(dims/256)) return;
    unsigned s=at%streams,chunk=(at/streams)%(dims/256),row=at/(streams*(dims/256));
    size_t start=((size_t)row*streams+s)*dims+chunk*256;
    float lanes[64];
    const unsigned order[3]={0,2,3};
    for (unsigned i=0;i<64;++i) {
        float one=val(out,start+4*i+1);float v=__fmul_rn(one,one);
        for (unsigned j=0;j<3;++j) { float x=val(out,start+4*i+order[j]);v=__fmaf_rn(x,x,v); }
        lanes[i]=v;
    }
    for (unsigned warp=0;warp<2;++warp)
        for (unsigned offset=16;offset;offset/=2)
            for (unsigned i=0;i<offset;++i)
                lanes[warp*32+i]=__fadd_rn(lanes[warp*32+i],lanes[warp*32+i+offset]);
    pss[at]=__fadd_rn(lanes[0],lanes[32]);
}
__global__ void norm(lie_cuda_hc_args a,void *out) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if (i>=(size_t)a.rows*a.streams*a.dims) return;
    unsigned row=i/(a.streams*a.dims),stream=(i/a.dims)%a.streams;double squares=0;
    for (unsigned c=0;c<a.dims/256;++c) squares+=((const float*)a.buffers[LIE_HC_PSS].data)[((size_t)row*(a.dims/256)+c)*a.streams+stream];
    double v=val(a.buffers[LIE_HC_H].data,i)/sqrt(squares/a.dims+(double)a.epsilon);
    save(out,i,v*((const float*)a.buffers[LIE_HC_SCALE].data)[i%(a.streams*a.dims)]);
}
__global__ void act(lie_cuda_hc_args a,unsigned parts,void *out,void *inj) {
    unsigned n=a.low+a.has_inject*a.streams;size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=(size_t)a.rows*n) return;unsigned row=i/n,col=i%n;float v;
    if (a.prefill) v=val(a.buffers[LIE_HC_DOWN].data,i);
    else {
        v=((const float*)a.buffers[LIE_HC_DOWN].data)[i];
        for (unsigned p=1;p<parts;++p) v=__fadd_rn(v,((const float*)a.buffers[LIE_HC_DOWN].data)[(size_t)p*a.rows*n+i]);
        v=round_bf(v);
    }
    double x=round_bf((double)v/a.streams),sigmoid=1.0/(1.0+exp(-x));
    if (col<a.low) save(out,(size_t)row*a.low+col,x*sigmoid);
    else save(inj,(size_t)row*a.streams+col-a.low,2.0*round_bf(sigmoid));
}
__global__ void mix(lie_cuda_hc_args a,void *out) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if (i>=(size_t)a.rows*a.dims) return;
    unsigned row=i/a.dims,d=i%a.dims;float total=0;
    for (unsigned s=0;s<a.streams;++s) {
        size_t j=((size_t)row*a.streams+s)*a.dims+d;
        double sig=round_bf(1.0/(1.0+exp(-(double)val(a.buffers[LIE_HC_UP].data,j))));
        total=__fadd_rn(total,round_bf(sig*val(a.buffers[LIE_HC_NORMED].data,j)));
    }
    save(out,i,(double)total/a.streams);
}
__global__ void sum(const void *x,unsigned rows,unsigned dims,unsigned streams,unsigned squares,double2 *out) {
    unsigned width=squares?256:32;size_t at=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (at>=(size_t)rows*streams*(dims/width)) return;
    size_t start;
    if (squares) {
        unsigned s=at%streams,chunk=(at/streams)%(dims/width),row=at/(streams*(dims/width));
        start=((size_t)row*streams+s)*dims+chunk*width;
    } else start=at*width;
    double v=0,mag=0;
    for (unsigned d=0;d<width;++d) { double term=val(x,start+d);if (squares) term*=term;v+=term;mag+=fabs(term); }
    // Four-adjacent sequential accumulation adds one rounding level compared
    // with a balanced tree: 3+5+1 for PSS, 3+3 for a group32 sum.
    double nu=(squares?9.0:6.0)*0x1p-24;out[at]=make_double2(v,nu/(1-nu)*mag+0x1p-120);
}
}
extern "C" cudaError_t lie_test_hc_writeback(const lie_cuda_hc_writeback_args *a,void *out) {
    size_t n=(size_t)a->rows*a->dims*a->streams;wb<<<(n+127)/128,128,0,(cudaStream_t)a->stream>>>(*a,out);return cudaGetLastError();
}
extern "C" cudaError_t lie_test_hc_writeback_pss(const lie_cuda_hc_writeback_args *a,const void *out,void *pss) {
    size_t n=(size_t)a->rows*a->streams*(a->dims/256);
    wb_tree<<<(n+31)/32,32,0,(cudaStream_t)a->stream>>>(out,(float*)pss,a->rows,a->dims,a->streams);
    return cudaGetLastError();
}
extern "C" cudaError_t lie_test_hc_stage(const lie_cuda_hc_args *a,unsigned stage,unsigned parts,void *out,void *inj) {
    size_t n=(size_t)a->rows*a->dims*a->streams;cudaStream_t s=(cudaStream_t)a->stream;
    if (stage==0) norm<<<(n+127)/128,128,0,s>>>(*a,out);
    else if (stage==1) { n=(size_t)a->rows*(a->low+a->has_inject*a->streams);act<<<(n+127)/128,128,0,s>>>(*a,parts,out,inj); }
    else { n=(size_t)a->rows*a->dims;mix<<<(n+127)/128,128,0,s>>>(*a,out); }
    return cudaGetLastError();
}
extern "C" cudaError_t lie_test_hc_sum(const void *x,unsigned rows,unsigned dims,unsigned streams,unsigned squares,void *out,cudaStream_t s) {
    size_t n=(size_t)rows*streams*(dims/(squares?256:32));
    sum<<<(n+127)/128,128,0,s>>>(x,rows,dims,streams,squares,(double2*)out);return cudaGetLastError();
}
