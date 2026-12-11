// SPDX-License-Identifier: MIT AND Apache-2.0
// Exact bounded-prefix fallback for private refinement. Preserve its
// TensorFold/MiaAI source pins and third_party notices. The fallback body is
// unchanged except for skipping fast rows; prefixes above1024 retain radix/
// emit. A separate fast kernel sorts only canonically rescored candidates.
#include "lie/cuda_qsa.h"
#include <cuda_runtime.h>
#include <climits>
namespace {
#include "qsa_select_prefix_compact_helpers.cuh"
constexpr unsigned NT=256,TB=4096,PREFIX=1024,TOP=512;
__device__ unsigned claim(unsigned mask,unsigned *count) {
    const unsigned lane=threadIdx.x%32,n=__popc(mask);
    unsigned base=0;
    if(!lane&&n)base=atomicAdd(count,n);
    base=__shfl_sync(0xffffffffu,base,0);
    return base+__popc(mask&((1u<<lane)-1u));
}
__device__ void global_digit(const float *scores,unsigned complete,unsigned shift,
                             Shared &s) {
    const unsigned t=threadIdx.x;
    if(t<256)s.hist[t]=0;
    __syncthreads();
    unsigned bad=0;
    for(unsigned tile=0;tile<complete;tile+=TB) {
#pragma unroll
        for(unsigned i=0;i<TB/NT;++i) {
            const unsigned at=tile+t*(TB/NT)+i;
            const bool valid=at<complete;const float value=valid?scores[at]:0;
            const unsigned k=key(value);
            bad|=valid&&!isfinite(value);
            const bool match=valid&&(shift==24||
                ((unsigned long long)k>>(shift+8))==
                ((unsigned long long)s.cut>>(shift+8)));
            const unsigned bin=match?((k>>shift)&255):256;
            const unsigned peers=__match_any_sync(0xffffffffu,bin);
            if(match&&t%32==(unsigned)(__ffs(peers)-1))
                atomicAdd(s.hist+bin,__popc(peers));
        }
    }
    // Reuse warp scratch only after every histogram writer is visible.
    const unsigned total_bad=sum<NT>(bad,s);
    if(!t)s.taken=total_bad;
    __syncthreads();
    if(!total_bad)select_digit<NT>(shift,s);
}
__device__ void cached_digit(const unsigned *keys,const unsigned *ids,
    unsigned count,unsigned shift,bool id_mode,unsigned float_cut,Shared &s) {
    const unsigned t=threadIdx.x;
    if(t<256)s.hist[t]=0;
    __syncthreads();
    for(unsigned base=0;base<count;base+=NT) {
        const unsigned at=base+t;
        const bool valid=at<count;
        const unsigned value=valid?(id_mode?65535u-ids[at]:keys[at]):0;
        const bool match=valid&&(!id_mode||keys[at]==float_cut)&&
            ((value>>(shift+8))==(s.cut>>(shift+8)));
        const unsigned bin=match?((value>>shift)&255):256;
        const unsigned peers=__match_any_sync(0xffffffffu,bin);
        if(match&&t%32==(unsigned)(__ffs(peers)-1))
            atomicAdd(s.hist+bin,__popc(peers));
    }
    __syncthreads();select_digit<NT>(shift,s);
}
__global__ __launch_bounds__(NT,4)
void refine_select_fallback(lie_cuda_qsa_select_args a,unsigned stride,
    const unsigned *global,const unsigned *upstream,unsigned *diagnostic,const unsigned *routes) {
    const unsigned t=threadIdx.x,row=blockIdx.x;
    if(routes[row]==1u)return;
    if(diagnostic&&!t)diagnostic[row]=0;
    unsigned end,complete;
    if(!begin<4,TOP>(a,end,complete,global,upstream))return;
    __shared__ Shared s;
    __shared__ unsigned prefix_keys[PREFIX],prefix_ids[PREFIX],chosen[TOP];
    __shared__ unsigned prefix_size,chosen_size;
    const float *scores=(const float*)a.scores.data+(size_t)row*stride;
    if(!t){s.cut=0;s.need=TOP;}
    __syncthreads();
    for(unsigned level=0;level<2;++level) {
        global_digit(scores,complete,24-8*level,s);
        if(s.taken) {
            if(!t)((unsigned*)a.status.data)[row]=LIE_QSA_SCORE_FAULT;
            return;
        }
    }
    const unsigned prefix_count=s.hist[(s.cut>>16)&255],prefix=s.cut>>16;
    // All warps must snapshot the selected count before either branch reuses
    // the histogram. A fast warp must not clear bins while peers still read.
    __syncthreads();
    if(prefix_count>PREFIX) {
        if(diagnostic&&!t)diagnostic[row]=2;
        for(unsigned level=0;level<2;++level) {
            global_digit(scores,complete,8-8*level,s);
            if(s.taken) {
                if(!t)((unsigned*)a.status.data)[row]=LIE_QSA_SCORE_FAULT;
                return;
            }
        }
        if(!t)s.taken=s.placed=0;
        __syncthreads();
        for(unsigned at=0;at<complete&&s.placed<TOP;at+=TB)
            emit_tile<TB,NT,4,TOP>(at,complete,scores,a,s);
        finish<4,TOP>(a,end,complete);return;
    }
    const unsigned expected_above=TOP-s.need;
    if(!t){prefix_size=chosen_size=0;}
    __syncthreads();
    for(unsigned base=0;base<complete;base+=NT) {
        const unsigned at=base+t;
        const bool valid=at<complete;
        const unsigned k=valid?key(scores[at]):0;
        const bool equal=valid&&(k>>16)==prefix,above=valid&&(k>>16)>prefix;
        const unsigned equal_mask=__ballot_sync(0xffffffffu,equal);
        const unsigned prefix_at=claim(equal_mask,&prefix_size);
        if(equal&&prefix_at<PREFIX){prefix_keys[prefix_at]=k;prefix_ids[prefix_at]=at;}
        const unsigned above_mask=__ballot_sync(0xffffffffu,above);
        const unsigned chosen_at=claim(above_mask,&chosen_size);
        if(above&&chosen_at<TOP)chosen[chosen_at]=at;
    }
    __syncthreads();
    if(prefix_size!=prefix_count||chosen_size!=expected_above) {
        if(!t)((unsigned*)a.status.data)[row]=LIE_QSA_SCORE_FAULT;
        return;
    }
    for(unsigned level=0;level<2;++level)
        cached_digit(prefix_keys,prefix_ids,prefix_count,8-8*level,false,0,s);
    const unsigned float_cut=s.cut,take_ties=s.need,ties=s.hist[s.cut&255];
    // Tie refinement reuses cut/need/hist; retain the float threshold in every
    // warp before thread0 changes that shared state to the ID-key domain.
    __syncthreads();
    unsigned id_cut=65535;
    if(ties>take_ties) {
        if(!t){s.cut=0;s.need=take_ties;}
        __syncthreads();
        for(unsigned level=0;level<2;++level)
            cached_digit(prefix_keys,prefix_ids,prefix_count,8-8*level,true,float_cut,s);
        id_cut=65535u-s.cut;
    }
    if(diagnostic&&!t)diagnostic[row]=ties>take_ties?5u:1u;
    for(unsigned base=0;base<prefix_count;base+=NT) {
        const unsigned at=base+t;
        const bool valid=at<prefix_count;
        const unsigned value=valid?prefix_keys[at]:0,id=valid?prefix_ids[at]:0;
        const bool take=valid&&(value>float_cut||(value==float_cut&&id<=id_cut));
        const unsigned mask=__ballot_sync(0xffffffffu,take);
        const unsigned chosen_at=claim(mask,&chosen_size);
        if(take&&chosen_at<TOP)chosen[chosen_at]=id;
    }
    __syncthreads();
    if(chosen_size!=TOP) {
        if(!t)((unsigned*)a.status.data)[row]=LIE_QSA_SCORE_FAULT;
        return;
    }
    for(unsigned width=2;width<=TOP;width*=2) {
        for(unsigned distance=width/2;distance;distance/=2) {
            const unsigned left=(t/distance)*(2*distance)+t%distance,right=left+distance;
            const unsigned x=chosen[left],y=chosen[right];const bool up=(left&width)==0;
            chosen[left]=up?min(x,y):max(x,y);chosen[right]=up?max(x,y):min(x,y);
            __syncthreads();
        }
    }
    for(unsigned at=t;at<TOP;at+=NT) {
#pragma unroll
        for(unsigned j=0;j<4;++j)
            ((int*)a.ids.data)[(size_t)row*2052+at*4+j]=(int)(chosen[at]*4+j);
    }
    finish<4,TOP>(a,end,complete);
}
// Fast rows sort only the canonically rescored candidate set. Exact score bits
// rank first, then lower block ID; the selected512 IDs are emitted ascending.
__global__ __launch_bounds__(NT,2)
void refine_select_fast(lie_cuda_qsa_select_args a,unsigned stride,
    const unsigned *global,const unsigned *upstream,const unsigned *routes,
    const unsigned *candidates,const unsigned *counts) {
    const unsigned row=blockIdx.x,t=threadIdx.x;
    if(routes[row]!=1u)return;
    unsigned end,complete;
    if(!begin<4,TOP>(a,end,complete,global,upstream))return;
    const unsigned count=counts[row];
    if(count<TOP||count>2048u) {
        if(!t)((unsigned*)a.status.data)[row]=LIE_QSA_SCORE_FAULT;
        return;
    }
    __shared__ unsigned long long ranks[2048];
    __shared__ unsigned chosen[TOP];
    __shared__ Shared scratch;
    const float *scores=(const float*)a.scores.data+(size_t)row*stride;
    unsigned bad=0;
    for(unsigned at=t;at<2048u;at+=NT) {
        unsigned id=at<count?candidates[(size_t)row*2048u+at]:UINT_MAX;
        const float value=id<complete?scores[id]:-1.f;
        const bool invalid=at<count&&(id>=complete||!isfinite(value)||value<0);
        bad|=invalid;
        ranks[at]=at<count&&!invalid?((unsigned long long)key(value)<<32)|(UINT_MAX-id):0;
    }
    const unsigned invalid=sum<NT>(bad,scratch);
    if(invalid) {
        if(!t)((unsigned*)a.status.data)[row]=LIE_QSA_SCORE_FAULT;
        return;
    }
    for(unsigned width=2;width<=2048u;width*=2)
        for(unsigned distance=width/2;distance;distance/=2) {
            for(unsigned pair=t;pair<1024u;pair+=NT) {
                const unsigned left=(pair/distance)*(2u*distance)+pair%distance,right=left+distance;
                const unsigned long long x=ranks[left],y=ranks[right];
                const bool descending=(left&width)==0;
                ranks[left]=descending?max(x,y):min(x,y);
                ranks[right]=descending?min(x,y):max(x,y);
            }
            __syncthreads();
        }
    for(unsigned at=t;at<TOP;at+=NT)chosen[at]=UINT_MAX-(unsigned)ranks[at];
    __syncthreads();
    for(unsigned width=2;width<=TOP;width*=2)
        for(unsigned distance=width/2;distance;distance/=2) {
            const unsigned left=(t/distance)*(2*distance)+t%distance,right=left+distance;
            const unsigned x=chosen[left],y=chosen[right];const bool up=(left&width)==0;
            chosen[left]=up?min(x,y):max(x,y);chosen[right]=up?max(x,y):min(x,y);
            __syncthreads();
        }
    for(unsigned at=t;at<TOP;at+=NT)
#pragma unroll
        for(unsigned j=0;j<4u;++j)((int*)a.ids.data)[(size_t)row*2052u+at*4u+j]=(int)(chosen[at]*4u+j);
    finish<4,TOP>(a,end,complete);
}
}
extern "C" cudaError_t lie_cuda_qsa_refine_select_fallback(const lie_cuda_qsa_select_args *a,
    unsigned stride,const unsigned *global,const unsigned *upstream,const unsigned *routes) {
    if(!a||!stride||!routes||!a->rows||a->rows>256u||a->budget!=2048u||a->ratio!=4u)return cudaErrorInvalidValue;
    refine_select_fallback<<<a->rows,NT,0,static_cast<cudaStream_t>(a->stream)>>>(*a,stride,global,upstream,nullptr,routes);
    return cudaGetLastError();
}
extern "C" cudaError_t lie_cuda_qsa_refine_select_fast(const lie_cuda_qsa_select_args *a,
    unsigned stride,const unsigned *global,const unsigned *upstream,const unsigned *routes,
    const unsigned *ids,const unsigned *counts) {
    if(!a||!stride||!routes||!ids||!counts||!a->rows||a->rows>256u||a->budget!=2048u||a->ratio!=4u)return cudaErrorInvalidValue;
    refine_select_fast<<<a->rows,NT,0,static_cast<cudaStream_t>(a->stream)>>>(*a,stride,global,upstream,routes,ids,counts);
    return cudaGetLastError();
}
extern "C" cudaError_t lie_cuda_qsa_refine_select_attributes(unsigned stage,cudaFuncAttributes *a) {
    if(!a||stage>1u)return cudaErrorInvalidValue;
    return stage?cudaFuncGetAttributes(a,refine_select_fast):cudaFuncGetAttributes(a,refine_select_fallback);
}
extern "C" cudaError_t lie_cuda_qsa_refine_select_occupancy(unsigned stage,int *blocks) {
    if(!blocks||stage>1u)return cudaErrorInvalidValue;
    return stage?cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,refine_select_fast,NT,0):
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,refine_select_fallback,NT,0);
}
