// SPDX-License-Identifier: MIT AND Apache-2.0
// CUDA translation of TensorFold attention.py selection, commit
// 191188075bca56a7c71074a79375eb4c1cb22e1c, and MiaAI tiled-selection patch
// c506d4c1498a32be7f8f9bd5555a2105caea9c10 (0004).
// Copyright (c) 2026 TensorFold contributors; Copyright (c) 2026 MiaAI-Lab.
// See third_party/TensorFold-LICENSE and third_party/MiaAI-TensorFold-LICENSE.
// Long selection follows the frozen v0.6.1 attention.py dispatch at
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788: TB4096/8 warps for
// rows>=64, TB8192/16 warps otherwise, tile-wide scans and TOP early stop.
// Selected RATIO4/TOP512/IDW2052 are constexpr as in that original path;
// retain third_party/tensorfold-v061-path/{LICENSE,NOTICE} as well.
// Current tiled digit selection follows the original parallel
// total - inclusive_prefix + histogram, max candidate and above-count flow.
// C contracts, native block reductions/scans and numerical-fault guards: LIE.
#include "lie/cuda_qsa.h"
#if LIE_SPARK_QSA_NATIVE_SELECT
#include "../../src/cuda_qsa_prefill_variants.h"
#endif
#include <cuda_runtime.h>
#include <cstdio>
namespace {
constexpr unsigned THREADS=512;
struct Shared { unsigned warp[16],hist[256],cut,need,taken,placed;unsigned long long lo,hi; };
__device__ unsigned key(float v) { unsigned bits=__float_as_uint(v);return bits&0x80000000u?~bits:bits|0x80000000u; }
template<unsigned NT> __device__ unsigned sum(unsigned v,Shared &s) {
    unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
    for (unsigned d=16;d;d/=2) v+=__shfl_xor_sync(0xffffffffu,v,d);
    if (!lane) s.warp[warp]=v;__syncthreads();
    unsigned total=lane<NT/32?s.warp[lane]:0;
    for(unsigned d=16;d;d/=2)total+=__shfl_xor_sync(0xffffffffu,total,d);
    __syncthreads();return total;
}
template<unsigned NT> __device__ unsigned scan(unsigned v,Shared &s,unsigned &total) {
    unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
    for (unsigned d=1;d<32;d*=2) { unsigned other=__shfl_up_sync(0xffffffffu,v,d);if (lane>=d) v+=other; }
    if (lane==31) s.warp[warp]=v;__syncthreads();
    unsigned prefix=lane<NT/32?s.warp[lane]:0;
    for(unsigned d=1;d<NT/32;d*=2) {
        unsigned other=__shfl_up_sync(0xffffffffu,prefix,d);if(lane>=d)prefix+=other;
    }
    total=__shfl_sync(0xffffffffu,prefix,NT/32-1);
    unsigned prior=warp?__shfl_sync(0xffffffffu,prefix,warp-1):0;
    __syncthreads();return v+prior;
}
template<unsigned NT> __device__ unsigned maximum(unsigned v,Shared &s) {
    unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
    for(unsigned d=16;d;d/=2) {
        unsigned other=__shfl_xor_sync(0xffffffffu,v,d);if(other>v)v=other;
    }
    if(!lane)s.warp[warp]=v;__syncthreads();
    unsigned result=lane<NT/32?s.warp[lane]:0;
    for(unsigned d=16;d;d/=2) {
        unsigned other=__shfl_xor_sync(0xffffffffu,result,d);if(other>result)result=other;
    }
    __syncthreads();return result;
}
template<unsigned NT> __device__ void select_digit(unsigned shift,Shared &s) {
    // Original hist[256] algorithm: atleast = sum(hist)-cumsum(hist)+hist;
    // d = max(where(atleast>=need,digits,-1)); need -= sum(hist[digits>d]).
    // Idle lanes in the 512-thread variant contribute zero, not extra bins.
    unsigned t=threadIdx.x,h=t<256?s.hist[t]:0,total;
    unsigned prefix=scan<NT>(h,s,total),atleast=total-prefix+h;
    // Encode the original -1 sentinel as zero so the unsigned reduction
    // keeps the full nonnegative digit range. A valid pass has need>0 and
    // at least need keys, so its maximum is always a real histogram bin.
    unsigned candidate=t<256 && atleast>=s.need?t+1:0;
    unsigned digit=maximum<NT>(candidate,s)-1;
    unsigned above=sum<NT>(t<256 && t>digit?h:0,s);
    if(!t) {s.need-=above;s.cut|=digit<<shift;}
    __syncthreads();
}
template<unsigned RATIO,unsigned TOP>
__device__ bool begin(lie_cuda_qsa_select_args a,unsigned &end,unsigned &complete,const unsigned *global,const unsigned *upstream) {
    unsigned row=blockIdx.x,p0=*(const unsigned*)a.position.data;
    const unsigned ratio=RATIO?RATIO:a.ratio,top=TOP?TOP:a.budget/ratio;
    bool valid=p0<=a.context && a.rows<=a.context-p0;
    bool fault=(global && *global) || (upstream && upstream[row]);
    end=valid?p0+row+1:0;complete=end/ratio;
    if (!threadIdx.x) {
        ((unsigned*)a.status.data)[row]=(valid?0:LIE_QSA_POSITION_FAULT)|(fault?LIE_QSA_UPSTREAM_FAULT:0);
        ((int*)a.counts.data)[row]=valid && !fault && complete<=top?(int)end:0;
        ((int*)a.sparse.data)[row]=0;
    }
    return valid && !fault && complete>top;
}
template<unsigned RATIO,unsigned TOP>
__device__ void emit(unsigned k,bool valid,unsigned b,lie_cuda_qsa_select_args a,Shared &s) {
    const unsigned ratio=RATIO?RATIO:a.ratio,top=TOP?TOP:a.budget/ratio,idw=(top+1)*ratio;
    unsigned equal=valid && k==s.cut,above=valid && k>s.cut,eq_total,chosen_total;
    unsigned eq_rank=scan<THREADS>(equal,s,eq_total)+s.taken;
    unsigned chosen=above || (equal && eq_rank<=s.need),place=scan<THREADS>(chosen,s,chosen_total)-1+s.placed;
    if (chosen) {
#pragma unroll
        for (unsigned i=0;i<ratio;++i) ((int*)a.ids.data)[(size_t)blockIdx.x*idw+(size_t)place*ratio+i]=(int)(b*ratio+i);
    }
    __syncthreads();if (!threadIdx.x) { s.taken+=eq_total;s.placed+=chosen_total; }__syncthreads();
}
template<unsigned RATIO,unsigned TOP> __device__ void finish(lie_cuda_qsa_select_args a,unsigned end,unsigned complete) {
    const unsigned ratio=RATIO?RATIO:a.ratio,top=TOP?TOP:a.budget/ratio,budget=top*ratio,idw=budget+ratio;
    unsigned t=threadIdx.x,tail=end-complete*ratio,row=blockIdx.x;
    if (t<tail) ((int*)a.ids.data)[(size_t)row*idw+budget+t]=(int)(complete*ratio+t);
    if (!t) { ((int*)a.counts.data)[row]=(int)(budget+tail);((int*)a.sparse.data)[row]=1; }
}
template<unsigned SLICES,unsigned RATIO,unsigned TOP> __global__ __launch_bounds__(THREADS) void small(lie_cuda_qsa_select_args a,unsigned stride,const unsigned *global,const unsigned *upstream) {
    unsigned end,complete;if (!begin<RATIO,TOP>(a,end,complete,global,upstream)) return;__shared__ Shared s;
    const unsigned top=TOP?TOP:a.budget/a.ratio;
    unsigned keys[SLICES],bad=0,t=threadIdx.x;const float *scores=(const float*)a.scores.data+(size_t)blockIdx.x*stride;
#pragma unroll
    for (unsigned i=0;i<SLICES;++i) { unsigned at=i*THREADS+t;float v=at<complete?scores[at]:0;bad|=at<complete && !isfinite(v);keys[i]=at<complete?key(v):0; }
    if (sum<THREADS>(bad,s)) { if (!t) ((unsigned*)a.status.data)[blockIdx.x]=LIE_QSA_SCORE_FAULT;return; }
    if (!t) { s.lo=0;s.hi=0xffffffffull; }__syncthreads();
    for (unsigned round=0;round<33;++round) {
        unsigned long long mid=(s.lo+s.hi+1)/2;unsigned threshold=(unsigned)mid,n=0;
#pragma unroll
        for (unsigned i=0;i<SLICES;++i) n+=(i*THREADS+t<complete && keys[i]>=threshold);
        unsigned count=sum<THREADS>(n,s);if (!t) { if (count>=top) s.lo=mid;else s.hi=mid-1; }__syncthreads();
    }
    unsigned above=0;
#pragma unroll
    for (unsigned i=0;i<SLICES;++i) above+=(i*THREADS+t<complete && keys[i]>(unsigned)s.lo);
    unsigned count=sum<THREADS>(above,s);if (!t) { s.cut=(unsigned)s.lo;s.need=top-count;s.taken=s.placed=0; }__syncthreads();
#pragma unroll
    for (unsigned i=0;i<SLICES;++i) emit<RATIO,TOP>(keys[i],i*THREADS+t<complete,i*THREADS+t,a,s);
    finish<RATIO,TOP>(a,end,complete);
}
/* Each thread owns an ordered contiguous portion of the upstream TB tile.
 * A local prefix plus one block scan yields its tile-wide cumsum. Both ranks
 * therefore cover TB elements before the next tile changes seen/placed. */
template<unsigned TB,unsigned NT,unsigned RATIO,unsigned TOP> __device__ void emit_tile(unsigned at,unsigned complete,
    const float *scores,lie_cuda_qsa_select_args a,Shared &s) {
    constexpr unsigned ITEMS=TB/NT;unsigned t=threadIdx.x,keys[ITEMS],equal_count=0;
    const unsigned ratio=RATIO?RATIO:a.ratio,top=TOP?TOP:a.budget/ratio,idw=(top+1)*ratio;
#pragma unroll
    for(unsigned i=0;i<ITEMS;++i) {
        unsigned b=at+t*ITEMS+i;keys[i]=b<complete?key(scores[b]):0;
        equal_count+=b<complete && keys[i]==s.cut;
    }
    unsigned equal_total,equal_before=s.taken+scan<NT>(equal_count,s,equal_total)-equal_count;
    unsigned chosen[ITEMS],chosen_count=0;
#pragma unroll
    for(unsigned i=0;i<ITEMS;++i) {
        unsigned b=at+t*ITEMS+i;bool valid=b<complete,equal=valid && keys[i]==s.cut;
        equal_before+=equal;chosen[i]=valid && (keys[i]>s.cut || (equal && equal_before<=s.need));
        chosen_count+=chosen[i];
    }
    unsigned chosen_total,place=s.placed+scan<NT>(chosen_count,s,chosen_total)-chosen_count;
#pragma unroll
    for(unsigned i=0;i<ITEMS;++i) if(chosen[i]) {
        unsigned b=at+t*ITEMS+i;
#pragma unroll
        for(unsigned j=0;j<ratio;++j)
            ((int*)a.ids.data)[(size_t)blockIdx.x*idw+(size_t)place*ratio+j]=(int)(b*ratio+j);
        ++place;
    }
    __syncthreads();if(!t) {s.taken+=equal_total;s.placed+=chosen_total;}__syncthreads();
}
template<unsigned TB,unsigned NT,unsigned RATIO,unsigned TOP> __global__ __launch_bounds__(NT) void tiled(lie_cuda_qsa_select_args a,unsigned stride,const unsigned *global,const unsigned *upstream) {
    static_assert(TB%NT==0 && NT>=256 && NT<=512,"Original QSA long tile geometry");
    unsigned end,complete;if (!begin<RATIO,TOP>(a,end,complete,global,upstream)) return;__shared__ Shared s;
    const unsigned top=TOP?TOP:a.budget/a.ratio;
    unsigned t=threadIdx.x;const float *scores=(const float*)a.scores.data+(size_t)blockIdx.x*stride;
    if (!t) { s.cut=0;s.need=top; }__syncthreads();
#pragma unroll
    for (unsigned level=0;level<4;++level) {
        if (t<256) s.hist[t]=0;__syncthreads();unsigned shift=24-8*level,bad=0;
        for (unsigned tile=0;tile<complete;tile+=TB) {
#pragma unroll
            for (unsigned i=0;i<TB/NT;++i) {
                unsigned at=tile+t*(TB/NT)+i;bool valid=at<complete;float v=valid?scores[at]:0;unsigned k=key(v);
                bad|=valid && !isfinite(v);
                bool match=valid && (!level || ((unsigned long long)k>>(shift+8))==((unsigned long long)s.cut>>(shift+8)));
                unsigned bin=match?((k>>shift)&255):256;
                unsigned peers=__match_any_sync(0xffffffffu,bin);
                if (match && t%32==(unsigned)(__ffs(peers)-1)) atomicAdd(s.hist+bin,__popc(peers));
            }
        }
        if (sum<NT>(bad,s)) { if (!t) ((unsigned*)a.status.data)[blockIdx.x]=LIE_QSA_SCORE_FAULT;return; }
        select_digit<NT>(shift,s);
    }
    if (!t) s.taken=s.placed=0;__syncthreads();
    for (unsigned at=0;at<complete && s.placed<top;at+=TB)
        emit_tile<TB,NT,RATIO,TOP>(at,complete,scores,a,s);
    finish<RATIO,TOP>(a,end,complete);
}
#if LIE_SPARK_QSA_NATIVE_SELECT
#include "qsa_select_register_emit.cuh"
#endif
template<unsigned RATIO,unsigned TOP> cudaError_t launch_select(const lie_cuda_qsa_select_args *a,
    const lie_cuda_qsa_select_sizes &s,const unsigned *global,const unsigned *upstream) {
    cudaStream_t stream=(cudaStream_t)a->stream;
    if (s.tiled) {
        if(a->rows>=64)tiled<4096,256,RATIO,TOP><<<a->rows,256,0,stream>>>(*a,s.blocks,global,upstream);
        else tiled<8192,512,RATIO,TOP><<<a->rows,512,0,stream>>>(*a,s.blocks,global,upstream);
    }
    else if (s.launch_blocks<=512) small<1,RATIO,TOP><<<a->rows,THREADS,0,stream>>>(*a,s.blocks,global,upstream);
    else if (s.launch_blocks<=1024) small<2,RATIO,TOP><<<a->rows,THREADS,0,stream>>>(*a,s.blocks,global,upstream);
    else if (s.launch_blocks<=2048) small<4,RATIO,TOP><<<a->rows,THREADS,0,stream>>>(*a,s.blocks,global,upstream);
    else if (s.launch_blocks<=4096) small<8,RATIO,TOP><<<a->rows,THREADS,0,stream>>>(*a,s.blocks,global,upstream);
    else if (s.launch_blocks<=8192) small<16,RATIO,TOP><<<a->rows,THREADS,0,stream>>>(*a,s.blocks,global,upstream);
    else if (s.launch_blocks<=16384) small<32,RATIO,TOP><<<a->rows,THREADS,0,stream>>>(*a,s.blocks,global,upstream);
    else small<64,RATIO,TOP><<<a->rows,THREADS,0,stream>>>(*a,s.blocks,global,upstream);
    return cudaGetLastError();
}
}
static lie_status enqueue(const lie_cuda_qsa_select_args *a,const unsigned *global,
    const unsigned *upstream,lie_error *e,[[maybe_unused]] bool register_emit=false) {
    lie_cuda_qsa_select_sizes s;lie_status status=lie_cuda_qsa_select_validate(a,&s,e);if (status!=LIE_OK) return status;
    cudaError_t r;
#if LIE_SPARK_QSA_NATIVE_SELECT
    if(register_emit&&lie_cuda_qsa_register_select(a->rows,a->context,a->ratio,a->budget)) {
        small_register_emit64<<<a->rows,THREADS,0,(cudaStream_t)a->stream>>>(
            *a,s.blocks,global,upstream);
        r=cudaGetLastError();
    } else
#endif
    {
        r=a->ratio==4&&a->budget==2048?launch_select<4,512>(a,s,global,upstream):
            launch_select<0,0>(a,s,global,upstream);
    }
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA QSA selection failed: %s; drain stream",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}

extern "C" lie_status lie_cuda_qsa_select_enqueue(const lie_cuda_qsa_select_args *a,lie_error *e) {
    return enqueue(a,nullptr,nullptr,e);
}
extern "C" lie_status lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *a,lie_cuda_span global,lie_cuda_span rows,lie_error *e) {
    lie_status st=lie_cuda_qsa_select_guard_validate(a,global,rows,e);if (st!=LIE_OK) return st;
    return enqueue(a,(const unsigned*)global.data,(const unsigned*)rows.data,e);
}
#if LIE_SPARK_QSA_NATIVE_SELECT
extern "C" lie_status lie_cuda_qsa_register_select_enqueue(const lie_cuda_qsa_select_args *a,
    lie_cuda_span global,lie_cuda_span rows,lie_error *e) {
    lie_status st=lie_cuda_qsa_select_guard_validate(a,global,rows,e);
    if(st!=LIE_OK)return st;
    return enqueue(a,(const unsigned*)global.data,(const unsigned*)rows.data,e,true);
}
#endif
