// SPDX-License-Identifier: MIT AND Apache-2.0
// Derived from qsa_refine_compact_vector4.cu at source SHA256
// 603688c5c4848fe6844ef20e2f0734e229902683e8e2608c40cceb16b66f45dd.
// Only the final live-score sentinel stores are removed. Discarded keys retain
// exact packed intervals in private unpublished scratch; canonical rescore and
// candidate-only selection still publish identical IDs/status. No precision or
// graph/loan/layout change. Retain qsa_select.cu / third_party provenance.
#include "lie/cuda_qsa.h"
#include "lie/cuda_qsa_score.h"
#include <cuda_runtime.h>
#include "cuda_qsa_interval_prefix.h"
#include "../../src/cuda_qsa_vector4.h"
extern "C" cudaError_t lie_cuda_qsa_refine_compact_packed(const lie_cuda_qsa_score_args *,
    unsigned,float *,const unsigned *,unsigned *,unsigned *,unsigned *,const unsigned *);
namespace {
namespace rank {
#include "qsa_select_prefix_compact_helpers.cuh"
}
constexpr unsigned NT=256,CAP=2048,TOP=512,ITEMS=4;
__device__ float radius(float norm) {
    const float upper=__fmul_ru(norm,8193.0f/8192.0f);
    return __fdiv_ru(__fmul_ru(upper,1.0f/8192.0f),11.31370830535888671875f);
}
__device__ uint4 load_words(const unsigned *p,unsigned at,unsigned complete) {
    if(at+3u<complete)return *(const uint4*)(p+at);
    return make_uint4(at<complete?p[at]:0u,at+1u<complete?p[at+1u]:0u,
        at+2u<complete?p[at+2u]:0u,0u);
}
__device__ float4 load_norms(const float *p,unsigned at,unsigned complete) {
    if(at+3u<complete)return *(const float4*)(p+at);
    return make_float4(at<complete?p[at]:0.f,at+1u<complete?p[at+1u]:0.f,
        at+2u<complete?p[at+2u]:0.f,0.f);
}
__device__ void store_words(unsigned *p,unsigned at,unsigned complete,uint4 v) {
    if(at+3u<complete){*(uint4*)(p+at)=v;return;}
    if(at<complete)p[at]=v.x;
    if(at+1u<complete)p[at+1u]=v.y;
    if(at+2u<complete)p[at+2u]=v.z;
}
__global__ void compact_candidates_vector4_retained(lie_cuda_qsa_score_args a,unsigned stride,
    const float *absolute,const unsigned *unsafe,unsigned *candidates,
    unsigned *counts,unsigned *routes,const unsigned *upstream) {
    const unsigned t=threadIdx.x,row=blockIdx.x,p0=*(const unsigned*)a.position.data;
    if(!t){counts[row]=0;routes[row]=0;}
    if((upstream&&*upstream)||*(const unsigned*)a.pool_status.data||
       p0>a.context||a.rows>a.context-p0)return;
    const unsigned complete=(p0+row+1)/4;
    if(complete<=TOP||((const unsigned*)a.row_status.data)[row])return;
    if(unsafe[row]){if(!t)routes[row]=2;return;}
    __shared__ rank::Shared s;
    __shared__ unsigned count;
    unsigned *words=(unsigned*)a.scores.data+(size_t)row*stride;
    const float *norms=absolute+(size_t)row*stride;
    if(!t){s.cut=0;s.need=TOP;count=0;}
    __syncthreads();
    for(unsigned level=0;level<2;++level) {
        const unsigned shift=24-8*level;
        s.hist[t]=0;__syncthreads();unsigned bad=0;
        for(unsigned base=0;base<complete;base+=NT*ITEMS) {
            const unsigned at=lie_qsa_vector4_key(base,t,0u);
            const uint4 raw=load_words(words,at,complete);
            const float4 norm=level?make_float4(0,0,0,0):load_norms(norms,at,complete);
            unsigned packed[4]={raw.x,raw.y,raw.z,raw.w};
            const float absolute4[4]={norm.x,norm.y,norm.z,norm.w};
#pragma unroll
            for(unsigned i=0;i<ITEMS;++i) {
                const bool valid=at+i<complete;unsigned word=packed[i];
                if(!level) {
                    const float value=__uint_as_float(word),n=absolute4[i];
                    const float error=radius(n);
                    bad|=valid&&(!isfinite(value)||value<0||!isfinite(n)||n<0||!isfinite(error));
                    const unsigned lower=rank::key(fmaxf(0.f,__fsub_rd(value,error)));
                    const unsigned upper=__float_as_uint(__fadd_ru(value,error));
                    word=lie_cuda_qsa_interval_pack(lower,upper);packed[i]=word;
                }
                const unsigned prefix=lie_cuda_qsa_interval_lower(word);
                const bool match=valid&&(!level||prefix>>8==s.cut>>24);
                const unsigned bin=match?((prefix>>(8u-8u*level))&255u):256u;
                const unsigned peers=__match_any_sync(0xffffffffu,bin);
                if(match&&t%32==(unsigned)(__ffs(peers)-1))atomicAdd(s.hist+bin,__popc(peers));
            }
            if(!level)store_words(words,at,complete,make_uint4(packed[0],packed[1],packed[2],packed[3]));
        }
        const unsigned invalid=rank::sum<NT>(bad,s);
        if(invalid){if(!t)routes[row]=2;return;}
        rank::select_digit<NT>(shift,s);
    }
    const unsigned coarse=s.cut>>16;
    __syncthreads();
    for(unsigned base=0;base<complete;base+=NT*ITEMS) {
        const unsigned at=lie_qsa_vector4_key(base,t,0u);
        const uint4 raw=load_words(words,at,complete);
        const unsigned packed[4]={raw.x,raw.y,raw.z,raw.w};
#pragma unroll
        for(unsigned i=0;i<ITEMS;++i) {
            const bool take=at+i<complete&&lie_cuda_qsa_interval_upper(packed[i])>=coarse;
            const unsigned mask=__ballot_sync(0xffffffffu,take);
            unsigned slot=0;if(!(t%32)&&mask)slot=atomicAdd(&count,__popc(mask));
            slot=__shfl_sync(0xffffffffu,slot,0)+__popc(mask&((1u<<(t%32))-1u));
            if(take&&slot<CAP)candidates[(size_t)row*CAP+slot]=at+i;
        }
        // Discarded packed words are not consumed by the healthy selector.
    }
    __syncthreads();if(!t){counts[row]=count;routes[row]=count>=TOP&&count<=CAP?1u:2u;}
}
}
extern "C" cudaError_t lie_cuda_qsa_refine_compact_vector4_retained(const lie_cuda_qsa_score_args *a,
    unsigned stride,float *absolute,const unsigned *unsafe,unsigned *ids,
    unsigned *counts,unsigned *routes,const unsigned *upstream) {
    if(!a||!a->rows||a->rows>256||!stride||a->budget!=2048||!absolute||!unsafe||!ids||!counts||!routes)return cudaErrorInvalidValue;
    if(!lie_qsa_vector4_eligible((uintptr_t)a->scores.data,(uintptr_t)absolute,stride))
        return lie_cuda_qsa_refine_compact_packed(a,stride,absolute,unsafe,ids,counts,routes,upstream);
    compact_candidates_vector4_retained<<<a->rows,NT,0,static_cast<cudaStream_t>(a->stream)>>>(*a,stride,absolute,unsafe,ids,counts,routes,upstream);
    return cudaGetLastError();
}
extern "C" cudaError_t lie_cuda_qsa_refine_compact_vector4_retained_attributes(cudaFuncAttributes *a) {
    return a?cudaFuncGetAttributes(a,compact_candidates_vector4_retained):cudaErrorInvalidValue;
}
extern "C" cudaError_t lie_cuda_qsa_refine_compact_vector4_retained_occupancy(int *blocks) {
    return blocks?cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,compact_candidates_vector4_retained,NT,0):cudaErrorInvalidValue;
}
