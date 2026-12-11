// SPDX-License-Identifier: MIT AND Apache-2.0
// Derived from qsa_select.cu::small<64,4,512>/emit in this repository.
// Preserve its TensorFold/MiaAI pins and notices in qsa_select.cu and
// third_party/{TensorFold-LICENSE,MiaAI-TensorFold-LICENSE,tensorfold-v061-path}.
// Only ordered emission changes: score keys and all33 threshold rounds remain
// literal. Include inside the qsa_select.cu anonymous namespace.
#ifndef LIE_QSA_SELECT_REGISTER_EMIT_CUH
#define LIE_QSA_SELECT_REGISTER_EMIT_CUH

__device__ void register_emit_offsets(unsigned *segments,Shared &s) {
    const unsigned t=threadIdx.x;
    const unsigned first=segments[2*t],second=segments[2*t+1];
    unsigned total;
    const unsigned before=scan<THREADS>(first+second,s,total)-first-second;
    segments[2*t]=before;segments[2*t+1]=before+first;
    __syncthreads();
}

__global__ __launch_bounds__(THREADS)
void small_register_emit64(lie_cuda_qsa_select_args a,unsigned stride,
                          const unsigned *global,const unsigned *upstream) {
    unsigned end,complete;
    if(!begin<4,512>(a,end,complete,global,upstream))return;
    __shared__ Shared s;
    __shared__ unsigned segments[64*16];
    unsigned keys[64],bad=0,t=threadIdx.x;
    const unsigned lane=t%32,warp=t/32;
    const float *scores=(const float*)a.scores.data+(size_t)blockIdx.x*stride;
#pragma unroll
    for(unsigned i=0;i<64;++i) {
        unsigned at=i*THREADS+t;
        float v=at<complete?scores[at]:0;
        bad|=at<complete&&!isfinite(v);keys[i]=at<complete?key(v):0;
    }
    if(sum<THREADS>(bad,s)) {
        if(!t)((unsigned*)a.status.data)[blockIdx.x]=LIE_QSA_SCORE_FAULT;
        return;
    }
    if(!t){s.lo=0;s.hi=0xffffffffull;}
    __syncthreads();
    for(unsigned round=0;round<33;++round) {
        unsigned long long mid=(s.lo+s.hi+1)/2;
        unsigned threshold=(unsigned)mid,n=0;
#pragma unroll
        for(unsigned i=0;i<64;++i)n+=(i*THREADS+t<complete&&keys[i]>=threshold);
        unsigned count=sum<THREADS>(n,s);
        if(!t){if(count>=512)s.lo=mid;else s.hi=mid-1;}
        __syncthreads();
    }
    unsigned above=0;
#pragma unroll
    for(unsigned i=0;i<64;++i)above+=(i*THREADS+t<complete&&keys[i]>(unsigned)s.lo);
    unsigned count=sum<THREADS>(above,s);
    if(!t){s.cut=(unsigned)s.lo;s.need=512-count;}
    __syncthreads();

    // Segments are in original slice-major/block-ID order, not thread order.
#pragma unroll
    for(unsigned i=0;i<64;++i) {
        bool equal=i*THREADS+t<complete&&keys[i]==s.cut;
        unsigned ballot=__ballot_sync(0xffffffffu,equal);
        if(!lane)segments[i*16+warp]=__popc(ballot);
    }
    __syncthreads();
    register_emit_offsets(segments,s);
    unsigned long long chosen=0;
    const unsigned through_lane=0xffffffffu>>(31-lane);
#pragma unroll
    for(unsigned i=0;i<64;++i) {
        bool valid=i*THREADS+t<complete,equal=valid&&keys[i]==s.cut;
        unsigned eq_ballot=__ballot_sync(0xffffffffu,equal);
        unsigned rank=segments[i*16+warp]+__popc(eq_ballot&through_lane);
        bool take=valid&&(keys[i]>s.cut||(equal&&rank<=s.need));
        chosen|=(unsigned long long)take<<i;
        // This warp alone consumes/overwrites its own segment. The ballot
        // joins all lanes after their equal-prefix reads before lane0 stores.
        unsigned taken=__ballot_sync(0xffffffffu,take);
        if(!lane)segments[i*16+warp]=__popc(taken);
    }
    __syncthreads();
    register_emit_offsets(segments,s);
    const unsigned before_lane=through_lane>>1;
#pragma unroll
    for(unsigned i=0;i<64;++i) {
        bool take=(chosen>>i)&1ull;
        unsigned taken=__ballot_sync(0xffffffffu,take);
        unsigned place=segments[i*16+warp]+__popc(taken&before_lane);
        if(take) {
#pragma unroll
            for(unsigned j=0;j<4;++j)
                ((int*)a.ids.data)[(size_t)blockIdx.x*2052+(size_t)place*4+j]=
                    (int)((i*THREADS+t)*4+j);
        }
    }
    finish<4,512>(a,end,complete);
}
#endif
