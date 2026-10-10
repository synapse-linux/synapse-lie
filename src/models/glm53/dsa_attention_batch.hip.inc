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

#if LIE_GLM53_DSA_VERIFY_SPLIT
/* Kyojin-style split-key attention for the 2-3 rows used by target
 * verification. AR decode and ordinary prefill retain their existing paths. */
__launch_bounds__(256) __global__ static void latent_verify_partial(
    float *scratch,const float *low,const __half *cache,const int32_t *ids,
    unsigned position,unsigned tokens) {
    const unsigned row=blockIdx.z,head=blockIdx.x,split=blockIdx.y,tid=threadIdx.x;
    const unsigned visible=position+row+1,count=visible<=2048?visible:2051;
    const unsigned chunk=(count+15)/16,first=split*chunk,last=min(first+chunk,count);
    const unsigned warp=tid>>5U,lane=tid&31U;
    low+=((size_t)row*64+head)*512;ids+=(size_t)row*2051;
    __shared__ float reduction[256],scores[129];
    float qv[16];
#pragma unroll
    for(unsigned d=0;d<16;++d)qv[d]=low[lane+d*32];
    float maximum=-INFINITY;
    for(unsigned base=first;base<last;base+=8) {
        const unsigned slot=base+warp;
        const int32_t id=slot<last?ids[slot]:-1;
        float score=0;
        if(id>=0 && (unsigned)id<visible) {
#pragma unroll
            for(unsigned d=0;d<16;++d)
                score=fmaf(qv[d],__half2float(cache[(size_t)(unsigned)id*512+lane+d*32]),score);
            for(unsigned offset=16;offset;offset>>=1)score+=__shfl_down(score,offset,32);
            if(!lane) {score*=0.0625f;scores[slot-first]=score;maximum=fmaxf(maximum,score);}
        } else if(!lane && slot<last)scores[slot-first]=-INFINITY;
    }
    __syncthreads();
    reduction[tid]=lane==0?maximum:-INFINITY;__syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {
        if(tid<stride)reduction[tid]=fmaxf(reduction[tid],reduction[tid+stride]);
        __syncthreads();
    }
    maximum=reduction[0];__syncthreads();
    const size_t partial=((size_t)row*64+head)*16+split;
    float *meta=scratch+((size_t)tokens*64*16*512)+partial*2;
    float *acc=scratch+partial*512;
    if(!isfinite(maximum)) {
        if(!tid){meta[0]=-INFINITY;meta[1]=0;}
        for(unsigned j=tid;j<512;j+=256)acc[j]=0;
        return;
    }
    float total=0;
    for(unsigned slot=first+tid;slot<last;slot+=256) {
        const unsigned local=slot-first;scores[local]=expf(scores[local]-maximum);total+=scores[local];
    }
    reduction[tid]=total;__syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {
        if(tid<stride)reduction[tid]+=reduction[tid+stride];
        __syncthreads();
    }
    total=reduction[0];__syncthreads();
    if(!tid){meta[0]=maximum;meta[1]=total;}
    for(unsigned j=tid;j<512;j+=256) {
        float sum=0;
        for(unsigned slot=first;slot<last;++slot) {
            const int32_t id=ids[slot];
            if(id>=0 && (unsigned)id<visible)
                sum=fmaf(scores[slot-first],__half2float(cache[(size_t)(unsigned)id*512+j]),sum);
        }
        acc[j]=sum;
    }
}

__launch_bounds__(256) __global__ static void latent_verify_combine(
    float *out,const float *scratch,unsigned tokens) {
    const unsigned row=blockIdx.y,head=blockIdx.x,tid=threadIdx.x;
    const size_t base=((size_t)row*64+head)*16;
    const float *meta=scratch+(size_t)tokens*64*16*512+base*2;
    float maximum=-INFINITY;
    for(unsigned split=tid;split<16;split+=256)maximum=fmaxf(maximum,meta[split*2]);
    __shared__ float reduction[256];
    reduction[tid]=maximum;__syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {
        if(tid<stride)reduction[tid]=fmaxf(reduction[tid],reduction[tid+stride]);
        __syncthreads();
    }
    maximum=reduction[0];__syncthreads();
    if(!isfinite(maximum)) {
        for(unsigned j=tid;j<512;j+=256)out[((size_t)row*64+head)*512+j]=0;
        return;
    }
    float local=0;
    for(unsigned split=tid;split<16;split+=256) {
        const float m=meta[split*2],l=meta[split*2+1];
        if(isfinite(m))local+=l*expf(m-maximum);
    }
    reduction[tid]=local;__syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {
        if(tid<stride)reduction[tid]+=reduction[tid+stride];
        __syncthreads();
    }
    const float total=fmaxf(reduction[0],1e-20f);__syncthreads();
    for(unsigned j=tid;j<512;j+=256) {
        float sum=0;
        for(unsigned split=0;split<16;++split) {
            const float m=meta[split*2];
            if(isfinite(m))sum=fmaf(scratch[base*512+(size_t)split*512+j],expf(m-maximum),sum);
        }
        out[((size_t)row*64+head)*512+j]=sum/total;
    }
}
#endif
