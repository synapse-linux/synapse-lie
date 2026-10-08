/* SPDX-License-Identifier: MIT */
/* Two Flash query heads consume the same selected latent rows. Share each
 * F16->F32 key/value load while retaining the original ascending512 dot,
 * 256-lane descending softmax trees and ascending selected-slot output sum.
 * No query/probability narrowing, online softmax, sink, RoPE or KV repacking.
 * Source candidate only; original scalar attention stays the GPU control. */
__global__ static void latent_attention_pairs(float *out,const float *low,
    const __half *cache,const int32_t *ids,unsigned position) {
    unsigned t=blockIdx.y,visible=position+t+1;
    unsigned count=visible<=2048?visible:2051,h=blockIdx.x*2,tid=threadIdx.x;
    out+=(size_t)t*64*512;low+=(size_t)t*64*512;ids+=(size_t)t*2051;
    __shared__ float reduction[2][256],scores[2][2051];
    float maximum0=-INFINITY,maximum1=-INFINITY;
    for(unsigned slot=tid;slot<count;slot+=256) {
        int32_t row=ids[slot];float sum0=-INFINITY,sum1=-INFINITY;
        if(row>=0 && static_cast<unsigned>(row)<visible) {
            sum0=0;sum1=0;
            for(unsigned j=0;j<512;++j) {
                float kv=__half2float(cache[(size_t)row*512+j]);
                sum0+=low[h*512+j]*kv;
                sum1+=low[(h+1)*512+j]*kv;
            }
            sum0*=0.0625f;sum1*=0.0625f;
        }
        scores[0][slot]=sum0;scores[1][slot]=sum1;
        maximum0=fmaxf(maximum0,sum0);maximum1=fmaxf(maximum1,sum1);
    }
    reduction[0][tid]=maximum0;reduction[1][tid]=maximum1;__syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {
        if(tid<stride) {
            reduction[0][tid]=fmaxf(reduction[0][tid],reduction[0][tid+stride]);
            reduction[1][tid]=fmaxf(reduction[1][tid],reduction[1][tid+stride]);
        }
        __syncthreads();
    }
    maximum0=reduction[0][0];maximum1=reduction[1][0];__syncthreads();
    bool valid0=isfinite(maximum0),valid1=isfinite(maximum1);
    if(!valid0 && !valid1) {
        for(unsigned j=tid;j<512;j+=256) {
            out[h*512+j]=0;out[(h+1)*512+j]=0;
        }
        return;
    }
    float total0=0,total1=0;
    for(unsigned slot=tid;slot<count;slot+=256) {
        if(valid0) {scores[0][slot]=expf(scores[0][slot]-maximum0);total0+=scores[0][slot];}
        if(valid1) {scores[1][slot]=expf(scores[1][slot]-maximum1);total1+=scores[1][slot];}
    }
    reduction[0][tid]=total0;reduction[1][tid]=total1;__syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {
        if(tid<stride) {
            reduction[0][tid]+=reduction[0][tid+stride];
            reduction[1][tid]+=reduction[1][tid+stride];
        }
        __syncthreads();
    }
    total0=fmaxf(reduction[0][0],1e-20f);total1=fmaxf(reduction[1][0],1e-20f);
    __syncthreads();
    for(unsigned j=tid;j<512;j+=256) {
        float sum0=0,sum1=0;
        for(unsigned slot=0;slot<count;++slot) {
            int32_t row=ids[slot];
            if(row>=0 && static_cast<unsigned>(row)<visible) {
                float kv=__half2float(cache[(size_t)row*512+j]);
                if(valid0)sum0+=scores[0][slot]/total0*kv;
                if(valid1)sum1+=scores[1][slot]/total1*kv;
            }
        }
        out[h*512+j]=sum0;out[(h+1)*512+j]=sum1;
    }
}
