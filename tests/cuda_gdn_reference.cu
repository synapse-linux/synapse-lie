// SPDX-License-Identifier: MIT
// Independent scalar GPU specification: no production kernel/helper included.
// Front keeps BF16 boundaries and the specified 32-lane reduction tree; state
// recurrence uses serial FP64 dot products instead of the optimized FP32 layout.
#include "lie/cuda_gdn.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
static __device__ float rb(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
static __device__ float val(const void *p,size_t i) { return __bfloat162float(((const __nv_bfloat16*)p)[i]); }
static __device__ float tree(float *x) {
    float old[32];
    for (int d=16;d;d/=2) { for (int i=0;i<32;++i) old[i]=x[i];for (int i=0;i<32;++i) x[i]=old[i]+old[i^d]; }
    return x[0];
}
static __device__ float conv(lie_cuda_gdn_args a,unsigned r,unsigned c,unsigned channels,unsigned pw) {
    float sum=0;
    for (unsigned t=0;t<4;++t) {
        unsigned src=r+t;
        float x=src<3?val(a.buffers[LIE_GDN_CONV_IN].data,src*channels+c):val(a.buffers[LIE_GDN_PROJECTION].data,(size_t)(src-3)*pw+c);
        sum=sum+val(a.buffers[LIE_GDN_CONV_WEIGHT].data,4*c+t)*x;
    }
    return rb(sum/(1+expf(-sum)));
}
static __global__ void front(lie_cuda_gdn_args a,float *q,float *k,__nv_bfloat16 *v,float *g,float *b) {
    unsigned head=blockIdx.x*blockDim.x+threadIdx.x,r=blockIdx.y;
    unsigned c=(2*a.nk+a.nv)*128,pw=c+a.nv*128+2*a.nv;
    if (head<a.nk) {
        for (unsigned part=0;part<2;++part) {
            float x[128],sum[32];
            for (unsigned i=0;i<128;++i) x[i]=conv(a,r,(part*a.nk+head)*128+i,c,pw);
            for (unsigned j=0;j<32;++j) { sum[j]=0;for (unsigned i=0;i<4;++i) sum[j]=sum[j]+x[4*j+i]*x[4*j+i]; }
            float inv=1/sqrtf(tree(sum)+1e-6f);if (!part) inv=inv*(1/sqrtf(128.0f));
            for (unsigned i=0;i<128;++i) (part?k:q)[((size_t)r*a.nk+head)*128+i]=x[i]*inv;
        }
    } else if (head<a.nk+a.nv) {
        unsigned h=head-a.nk;
        for (unsigned i=0;i<128;++i) v[((size_t)r*a.nv+h)*128+i]=__float2bfloat16_rn(conv(a,r,(2*a.nk+h)*128+i,c,pw));
        size_t at=(size_t)r*pw+c+a.nv*128+h;
        float av=val(a.buffers[LIE_GDN_PROJECTION].data,at+a.nv)+((float*)a.buffers[LIE_GDN_DT_BIAS].data)[h];
        float sp=av>20?av:log1pf(expf(av));
        float stored=((float*)a.buffers[LIE_GDN_A_LOG].data)[h];
        float decay=a.convention==LIE_GDN_GGUF_TILED?stored:-expf(stored);
        g[r*a.nv+h]=expf(decay*sp);
        b[r*a.nv+h]=rb(1/(1+expf(-val(a.buffers[LIE_GDN_PROJECTION].data,at))));
    }
}
static __global__ void recurrence(lie_cuda_gdn_args a,const float *q,const float *k,const __nv_bfloat16 *v,
                                 const float *g,const float *b,float *last,__nv_bfloat16 *y) {
    unsigned row=blockIdx.x*blockDim.x+threadIdx.x;if (row>=a.nv*128) return;
    unsigned hv=row/128,hk=a.convention==LIE_GDN_GGUF_TILED?hv%a.nk:hv/(a.nv/a.nk);double s[128];
    for (unsigned i=0;i<128;++i) s[i]=((float*)a.buffers[LIE_GDN_STATE_IN].data)[(size_t)row*128+i];
    for (unsigned r=0;r<a.rows;++r) {
        size_t base=((size_t)r*a.nk+hk)*128;double mem=0;
        for (unsigned i=0;i<128;++i) { s[i]*=(double)g[r*a.nv+hv];mem+=s[i]*(double)k[base+i]; }
        double delta=((double)__bfloat162float(v[(size_t)r*a.nv*128+row])-mem)*(double)b[r*a.nv+hv],out=0;
        for (unsigned i=0;i<128;++i) { s[i]+=(double)k[base+i]*delta;out+=s[i]*(double)q[base+i]; }
        y[(size_t)r*a.nv*128+row]=__float2bfloat16_rn((float)out);
    }
    for (unsigned i=0;i<128;++i) last[(size_t)row*128+i]=(float)s[i];
}
static __global__ void back(lie_cuda_gdn_args a,const __nv_bfloat16 *y,__nv_bfloat16 *out) {
    unsigned hv=blockIdx.x*blockDim.x+threadIdx.x,r=blockIdx.y;if (hv>=a.nv) return;
    size_t base=((size_t)r*a.nv+hv)*128;float sum[32];
    for (unsigned j=0;j<32;++j) { sum[j]=0;for (unsigned i=0;i<4;++i) { float v=__bfloat162float(y[base+4*j+i]);sum[j]+=v*v; } }
    float inv=1/sqrtf(tree(sum)/128+a.epsilon);
    unsigned c=(2*a.nk+a.nv)*128,pw=c+a.nv*128+2*a.nv;
    for (unsigned i=0;i<128;++i) {
        float yn=rb(rb(__bfloat162float(y[base+i])*inv)*val(a.buffers[LIE_GDN_NORM].data,i));
        float z=val(a.buffers[LIE_GDN_PROJECTION].data,(size_t)r*pw+c+hv*128+i);
        out[base+i]=__float2bfloat16_rn(yn*(1/(1+expf(-z))));
    }
}
extern "C" cudaError_t lie_test_gdn_reference(const lie_cuda_gdn_args *a,lie_cuda_gdn_args *ref,cudaStream_t stream) {
    auto f=[&](unsigned i) { return (float*)ref->buffers[i].data; };
    auto h=[&](unsigned i) { return (__nv_bfloat16*)ref->buffers[i].data; };
    front<<<dim3((a->nk+a->nv+31)/32,a->rows),32,0,stream>>>(*a,f(LIE_GDN_Q),f(LIE_GDN_K),h(LIE_GDN_V),f(LIE_GDN_G),f(LIE_GDN_BETA));
    cudaError_t r=cudaGetLastError();if (r!=cudaSuccess) return r;
    recurrence<<<(a->nv*128+63)/64,64,0,stream>>>(*a,f(LIE_GDN_Q),f(LIE_GDN_K),h(LIE_GDN_V),f(LIE_GDN_G),f(LIE_GDN_BETA),f(LIE_GDN_STATE_OUT),h(LIE_GDN_Y));
    r=cudaGetLastError();if (r!=cudaSuccess) return r;
    back<<<dim3((a->nv+31)/32,a->rows),32,0,stream>>>(*a,h(LIE_GDN_Y),h(LIE_GDN_OUTPUT));
    return cudaGetLastError();
}
