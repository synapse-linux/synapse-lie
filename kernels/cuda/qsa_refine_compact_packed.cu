// SPDX-License-Identifier: MIT AND Apache-2.0
// Private exact filter specialized from qsa_refine_candidates.cu. Histogram
// helpers retain TensorFold/MiaAI/Triton provenance and third_party notices.
// Pack exactly the two16-bit interval prefixes used by the original cut;
// original BF16 operands and the public score primitive are untouched.
#include "lie/cuda_qsa.h"
#include "lie/cuda_qsa_score.h"
#include <cuda_runtime.h>
#include "cuda_qsa_interval_prefix.h"
namespace {
namespace rank {
#include "qsa_select_prefix_compact_helpers.cuh"
}
constexpr unsigned NT=256,CAP=2048,TOP=512;
__device__ float radius(float norm) {
    const float upper=__fmul_ru(norm,8193.0f/8192.0f);
    return __fdiv_ru(__fmul_ru(upper,1.0f/8192.0f),11.31370830535888671875f);
}
__global__ void compact_candidates_packed(lie_cuda_qsa_score_args a,unsigned stride,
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
        for(unsigned base=0;base<complete;base+=NT) {
            const unsigned at=base+t;const bool valid=at<complete;
            unsigned word=valid?words[at]:0u;
            if(!level) {
                const float value=__uint_as_float(word),norm=valid?norms[at]:0.f;
                const float error=radius(norm);
                bad|=valid&&(!isfinite(value)||value<0||!isfinite(norm)||norm<0||!isfinite(error));
                const unsigned lower=rank::key(fmaxf(0.f,__fsub_rd(value,error)));
                const unsigned upper=__float_as_uint(__fadd_ru(value,error));
                word=lie_cuda_qsa_interval_pack(lower,upper);
                if(valid)words[at]=word;
            }
            const unsigned prefix=lie_cuda_qsa_interval_lower(word);
            const bool match=valid&&(!level||prefix>>8==s.cut>>24);
            const unsigned bin=match?((prefix>>(8u-8u*level))&255u):256u;
            const unsigned peers=__match_any_sync(0xffffffffu,bin);
            if(match&&t%32==(unsigned)(__ffs(peers)-1))atomicAdd(s.hist+bin,__popc(peers));
        }
        const unsigned invalid=rank::sum<NT>(bad,s);
        // Packed words are private/dirty on failure. Mode2 rescoring overwrites the
        // entire live row from original BF16 operands before final selection.
        if(invalid){if(!t)routes[row]=2;return;}
        rank::select_digit<NT>(shift,s);
    }
    const unsigned coarse=s.cut>>16;
    __syncthreads();
    for(unsigned base=0;base<complete;base+=NT) {
        const unsigned at=base+t;const bool valid=at<complete;
        const bool take=valid&&lie_cuda_qsa_interval_upper(words[at])>=coarse;
        const unsigned mask=__ballot_sync(0xffffffffu,take);
        unsigned slot=0;
        if(!(t%32)&&mask)slot=atomicAdd(&count,__popc(mask));
        slot=__shfl_sync(0xffffffffu,slot,0)+__popc(mask&((1u<<(t%32))-1u));
        if(take&&slot<CAP)candidates[(size_t)row*CAP+slot]=at;
        if(valid)words[at]=0xbf800000u;
    }
    __syncthreads();
    if(!t){counts[row]=count;routes[row]=count>=TOP&&count<=CAP?1u:2u;}
}
}
extern "C" cudaError_t lie_cuda_qsa_refine_compact_packed(const lie_cuda_qsa_score_args *a,
    unsigned stride,float *absolute,const unsigned *unsafe,unsigned *ids,
    unsigned *counts,unsigned *routes,const unsigned *upstream) {
    if(!a||!a->rows||a->rows>256||!stride||a->budget!=2048||!absolute||!unsafe||!ids||!counts||!routes)return cudaErrorInvalidValue;
    compact_candidates_packed<<<a->rows,NT,0,static_cast<cudaStream_t>(a->stream)>>>(*a,stride,absolute,unsafe,ids,counts,routes,upstream);
    return cudaGetLastError();
}
extern "C" cudaError_t lie_cuda_qsa_refine_compact_packed_attributes(cudaFuncAttributes *a) {
    return a?cudaFuncGetAttributes(a,compact_candidates_packed):cudaErrorInvalidValue;
}
extern "C" cudaError_t lie_cuda_qsa_refine_compact_packed_occupancy(int *blocks) {
    return blocks?cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,compact_candidates_packed,NT,0):cudaErrorInvalidValue;
}
