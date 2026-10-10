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
enum { kVerifySplits=12,kVerifyHeadPairs=32,kVerifyKeysPerSplit=171 };
static_assert(kVerifySplits==LIE_GLM53_DSA_VERIFY_SPLITS && kVerifyHeadPairs*2==64);
/* Kyojin's multi-row geometry: 12 selected-key partitions and two heads per
 * CTA. Each key fragment is loaded once and contributes to both head scores
 * and both value accumulators. AR decode and ordinary prefill stay separate. */
__launch_bounds__(256) __global__ static void latent_verify_partial(
    float *scratch,const float *low,const __half *cache,const int32_t *ids,
    unsigned position,unsigned tokens) {
    const unsigned row=blockIdx.z,head0=blockIdx.x*2,split=blockIdx.y,tid=threadIdx.x;
    const unsigned visible=position+row+1,count=visible<=2048?visible:2051;
    const unsigned chunk=(count+kVerifySplits-1)/kVerifySplits;
    const unsigned first=split*chunk,last=min(first+chunk,count);
    const unsigned warp=tid>>5U,lane=tid&31U;
    low+=(size_t)row*64*512;ids+=(size_t)row*2051;
    __shared__ float reduction[2][256],scores[2][kVerifyKeysPerSplit];
    float qv0[16],qv1[16];
#pragma unroll
    for(unsigned d=0;d<16;++d) {
        qv0[d]=low[(size_t)head0*512+lane+d*32];
        qv1[d]=low[(size_t)(head0+1)*512+lane+d*32];
    }
    float maximum0=-INFINITY,maximum1=-INFINITY;
    for(unsigned base=first;base<last;base+=8) {
        const unsigned slot=base+warp;
        const int32_t id=slot<last?ids[slot]:-1;
        float score0=0,score1=0;
        if(id>=0 && (unsigned)id<visible) {
#pragma unroll
            for(unsigned d=0;d<16;++d) {
                const float kv=__half2float(cache[(size_t)(unsigned)id*512+lane+d*32]);
                score0=fmaf(qv0[d],kv,score0);score1=fmaf(qv1[d],kv,score1);
            }
            for(unsigned offset=16;offset;offset>>=1) {
                score0+=__shfl_down(score0,offset,32);
                score1+=__shfl_down(score1,offset,32);
            }
            if(!lane) {
                score0*=0.0625f;score1*=0.0625f;
                scores[0][slot-first]=score0;scores[1][slot-first]=score1;
                maximum0=fmaxf(maximum0,score0);maximum1=fmaxf(maximum1,score1);
            }
        } else if(!lane && slot<last) {
            scores[0][slot-first]=-INFINITY;scores[1][slot-first]=-INFINITY;
        }
    }
    __syncthreads();
    reduction[0][tid]=lane==0?maximum0:-INFINITY;
    reduction[1][tid]=lane==0?maximum1:-INFINITY;__syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {
        if(tid<stride) {
            reduction[0][tid]=fmaxf(reduction[0][tid],reduction[0][tid+stride]);
            reduction[1][tid]=fmaxf(reduction[1][tid],reduction[1][tid+stride]);
        }
        __syncthreads();
    }
    maximum0=reduction[0][0];maximum1=reduction[1][0];__syncthreads();
    const size_t partial=((size_t)row*64+head0)*kVerifySplits+split;
    float *meta=scratch+((size_t)tokens*64*kVerifySplits*512)+partial*2;
    float *acc0=scratch+partial*512,*acc1=acc0+(size_t)kVerifySplits*512;
    float total0=0,total1=0;
    for(unsigned slot=first+tid;slot<last;slot+=256) {
        const unsigned local=slot-first;
        if(isfinite(maximum0)) {scores[0][local]=expf(scores[0][local]-maximum0);total0+=scores[0][local];}
        if(isfinite(maximum1)) {scores[1][local]=expf(scores[1][local]-maximum1);total1+=scores[1][local];}
    }
    reduction[0][tid]=total0;reduction[1][tid]=total1;__syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {
        if(tid<stride) {
            reduction[0][tid]+=reduction[0][tid+stride];
            reduction[1][tid]+=reduction[1][tid+stride];
        }
        __syncthreads();
    }
    total0=reduction[0][0];total1=reduction[1][0];__syncthreads();
    if(!tid) {
        meta[0]=maximum0;meta[1]=isfinite(maximum0)?total0:0;
        meta[2*kVerifySplits]=maximum1;
        meta[2*kVerifySplits+1]=isfinite(maximum1)?total1:0;
    }
    for(unsigned j=tid;j<512;j+=256) {
        float sum0=0,sum1=0;
        for(unsigned slot=first;slot<last;++slot) {
            const int32_t id=ids[slot];
            if(id>=0 && (unsigned)id<visible) {
                const float kv=__half2float(cache[(size_t)(unsigned)id*512+j]);
                if(isfinite(maximum0))sum0=fmaf(scores[0][slot-first],kv,sum0);
                if(isfinite(maximum1))sum1=fmaf(scores[1][slot-first],kv,sum1);
            }
        }
        acc0[j]=sum0;acc1[j]=sum1;
    }
}

__launch_bounds__(256) __global__ static void latent_verify_combine(
    float *out,const float *scratch,unsigned tokens) {
    const unsigned row=blockIdx.y,head=blockIdx.x,tid=threadIdx.x;
    const size_t base=((size_t)row*64+head)*kVerifySplits;
    const float *meta=scratch+(size_t)tokens*64*kVerifySplits*512+base*2;
    float maximum=-INFINITY;
    for(unsigned split=tid;split<kVerifySplits;split+=256)maximum=fmaxf(maximum,meta[split*2]);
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
    for(unsigned split=tid;split<kVerifySplits;split+=256) {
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
        for(unsigned split=0;split<kVerifySplits;++split) {
            const float m=meta[split*2];
            if(isfinite(m))sum=fmaf(scratch[base*512+(size_t)split*512+j],expf(m-maximum),sum);
        }
        out[((size_t)row*64+head)*512+j]=sum/total;
    }
}
#endif
