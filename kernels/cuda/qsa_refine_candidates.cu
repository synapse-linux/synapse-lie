// SPDX-License-Identifier: MIT AND Apache-2.0
// Private exact-refinement stages. Histogram helpers and scalar rescore retain
// qsa_select.cu / qsa_score_key_tiles.cuh TensorFold/MiaAI/Triton provenance and
// third_party notices. No approximate score is a public neural result.
#include "lie/cuda_qsa.h"
#include "lie/cuda_qsa_score.h"
#include "triton_f32.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <climits>
namespace {
#include "qsa_score_query_helpers.cuh"
namespace rank {
#include "qsa_select_prefix_compact_helpers.cuh"
}
constexpr unsigned NT=256,CAP=2048,TOP=512,RESCORE_NT=128;
// For the lossless F16 carrier only: gamma256 and two div.full2ulp terms
// are bounded by1/8192 of an outward upper absolute-products sum. See the
// accompanying derivation. This is NOT the old conditional BF16 MMA bound.
__device__ float radius(float norm) {
    const float upper=__fmul_ru(norm,8193.0f/8192.0f);
    return __fdiv_ru(__fmul_ru(upper,1.0f/8192.0f),11.31370830535888671875f);
}
__global__ void compact_candidates(lie_cuda_qsa_score_args a,unsigned stride,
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
    float *scores=(float*)a.scores.data+(size_t)row*stride;
    const float *norms=absolute+(size_t)row*stride;
    if(!t){s.cut=0;s.need=TOP;count=0;}
    __syncthreads();
    for(unsigned level=0;level<2;++level) {
        const unsigned shift=24-8*level;
        s.hist[t]=0;__syncthreads();unsigned bad=0;
        for(unsigned base=0;base<complete;base+=NT) {
            const unsigned at=base+t;const bool valid=at<complete;
            const float value=valid?scores[at]:0,norm=valid?norms[at]:0;
            const float error=radius(norm);
            bad|=valid&&(!isfinite(value)||value<0||!isfinite(norm)||norm<0||!isfinite(error));
            const unsigned lower=rank::key(fmaxf(0.f,__fsub_rd(value,error)));
            const bool match=valid&&(!level||lower>>24==s.cut>>24);
            const unsigned bin=match?((lower>>shift)&255u):256u;
            const unsigned peers=__match_any_sync(0xffffffffu,bin);
            if(match&&t%32==(unsigned)(__ffs(peers)-1))atomicAdd(s.hist+bin,__popc(peers));
        }
        const unsigned invalid=rank::sum<NT>(bad,s);
        if(invalid){if(!t)routes[row]=2;return;}
        rank::select_digit<NT>(shift,s);
    }
    const float coarse=__uint_as_float(s.cut&0x7fffffffu);
    __syncthreads();
    for(unsigned base=0;base<complete;base+=NT) {
        const unsigned at=base+t;const bool valid=at<complete;
        const bool take=valid&&__fadd_ru(scores[at],radius(norms[at]))>=coarse;
        const unsigned mask=__ballot_sync(0xffffffffu,take);
        unsigned slot=0;
        if(!(t%32)&&mask)slot=atomicAdd(&count,__popc(mask));
        slot=__shfl_sync(0xffffffffu,slot,0)+__popc(mask&((1u<<(t%32))-1u));
        if(take&&slot<CAP)candidates[(size_t)row*CAP+slot]=at;
        // Only this private joint contract permits finite negative sentinels.
        // Every retained candidate is subsequently overwritten canonically.
        if(valid)scores[at]=-1.f;
    }
    __syncthreads();
    if(!t){counts[row]=count;routes[row]=count>=TOP&&count<=CAP?1u:2u;}
}

__global__ void rescore_candidates(lie_cuda_qsa_score_args a,unsigned stride,
    const unsigned *candidates,const unsigned *counts,const unsigned *routes,
    const unsigned *upstream) {
    constexpr unsigned KEY_ROWS=4,KEY_TILE=32;
    const unsigned row=blockIdx.x,t=threadIdx.x,p0=*(const unsigned*)a.position.data;
    const unsigned mode=routes[row];
    if((upstream&&*upstream)||*(const unsigned*)a.pool_status.data||
       p0>a.context||a.rows>a.context-p0||(mode!=1&&mode!=2))return;
    // Malformed private metadata must not widen the candidate loan. The fast
    // selector reports a score fault for this count before reading any IDs.
    if(mode==1&&(counts[row]<TOP||counts[row]>CAP))return;
    const unsigned complete=(p0+row+1)/4,n=mode==1?counts[row]:complete;
    const unsigned lane=t%16,mask=t%32<16?0x0000ffffu:0xffff0000u;
    // At most64 CTAs per row. Full fallback loops on the device, avoiding a
    // second huge grid of inactive fallback CTAs in ordinary successful rows.
    for(unsigned base=blockIdx.y*KEY_TILE;base<n;base+=64*KEY_TILE) {
        const unsigned slot=base+t/16;
        unsigned id[KEY_ROWS];unsigned short key[KEY_ROWS][8];bool bad[KEY_ROWS]={false};
#pragma unroll
        for(unsigned r=0;r<KEY_ROWS;++r) {
            const unsigned at=slot+r*8;
            id[r]=at<n?(mode==1?candidates[(size_t)row*CAP+at]:at):UINT_MAX;
            const uint4 value=id[r]<complete?load8((const bf16*)a.pooled.data+
                (size_t)id[r]*128+lane*8):make_uint4(0,0,0,0);
#pragma unroll
            for(unsigned i=0;i<8;++i){key[r][i]=component_bits(value,i);bad[r]|=!finite_bits(key[r][i]);}
        }
        float total[KEY_ROWS]={0};
#pragma unroll
        for(unsigned h=0;h<4;++h) {
            const uint4 input=load8((const bf16*)a.queries.data+((size_t)row*4+h)*128+lane*8);
            unsigned short query[8];bool query_bad=false;
#pragma unroll
            for(unsigned i=0;i<8;++i){query[i]=component_bits(input,i);query_bad|=!finite_bits(query[i]);}
#pragma unroll
            for(unsigned r=0;r<KEY_ROWS;++r) {
                float dot=__fmul_rn(__bfloat162float(__ushort_as_bfloat16(key[r][1])),
                                   __bfloat162float(__ushort_as_bfloat16(query[1])));
                dot=score_fma(key[r][0],query[0],dot);bad[r]|=query_bad;
#pragma unroll
                for(unsigned i=2;i<8;++i)dot=score_fma(key[r][i],query[i],dot);
                for(unsigned step=8;step;step/=2)dot=__fadd_rn(dot,__shfl_xor_sync(0xffffffffu,dot,step,16));
                bad[r]|=!isfinite(dot);total[r]=__fadd_rn(total[r],fmaxf(dot,0.f));
            }
        }
#pragma unroll
        for(unsigned r=0;r<KEY_ROWS;++r) {
            const float value=full_div(total[r],11.31370830535888671875f);bad[r]|=!isfinite(value);
            const bool invalid=__any_sync(mask,bad[r]);
            if(!lane&&id[r]<complete) {
                if(invalid)atomicOr((unsigned*)a.row_status.data+row,LIE_QSA_DOT_NUMERIC);
                else ((float*)a.scores.data)[(size_t)row*stride+id[r]]=value;
            }
        }
    }
}
}
extern "C" cudaError_t lie_cuda_qsa_refine_compact(const lie_cuda_qsa_score_args *a,
    unsigned stride,const float *absolute,const unsigned *unsafe,unsigned *ids,
    unsigned *counts,unsigned *routes,const unsigned *upstream) {
    if(!a||!a->rows||a->rows>256||!stride||a->budget!=2048||!absolute||!unsafe||!ids||!counts||!routes)return cudaErrorInvalidValue;
    compact_candidates<<<a->rows,NT,0,static_cast<cudaStream_t>(a->stream)>>>(*a,stride,absolute,unsafe,ids,counts,routes,upstream);
    return cudaGetLastError();
}
extern "C" cudaError_t lie_cuda_qsa_refine_rescore(const lie_cuda_qsa_score_args *a,
    unsigned stride,const unsigned *ids,const unsigned *counts,const unsigned *routes,
    const unsigned *upstream) {
    if(!a||!a->rows||a->rows>256||!stride||a->budget!=2048||!ids||!counts||!routes)return cudaErrorInvalidValue;
    rescore_candidates<<<dim3(a->rows,64),RESCORE_NT,0,static_cast<cudaStream_t>(a->stream)>>>(*a,stride,ids,counts,routes,upstream);
    return cudaGetLastError();
}
extern "C" cudaError_t lie_cuda_qsa_refine_candidates_attributes(unsigned stage,cudaFuncAttributes *a) {
    if(!a||stage>1u)return cudaErrorInvalidValue;
    return stage?cudaFuncGetAttributes(a,rescore_candidates):cudaFuncGetAttributes(a,compact_candidates);
}
extern "C" cudaError_t lie_cuda_qsa_refine_candidates_occupancy(unsigned stage,int *blocks) {
    if(!blocks||stage>1u)return cudaErrorInvalidValue;
    return stage?cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,rescore_candidates,RESCORE_NT,0):
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,compact_candidates,NT,0);
}
