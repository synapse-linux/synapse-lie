// SPDX-License-Identifier: MIT
// CUDA translation of TensorFold attention.py selection, commit
// 191188075bca56a7c71074a79375eb4c1cb22e1c, and MiaAI tiled-selection patch
// c506d4c1498a32be7f8f9bd5555a2105caea9c10 (0004).
// Copyright (c) 2026 TensorFold contributors; Copyright (c) 2026 MiaAI-Lab.
// See third_party/TensorFold-LICENSE and third_party/MiaAI-TensorFold-LICENSE.
// C contracts, native block reductions/scans and numerical-fault guards: LIE.
#include "lie/cuda_qsa.h"
#include <cuda_runtime.h>
#include <cstdio>
namespace {
constexpr unsigned THREADS=512;
struct Shared { unsigned warp[16],hist[256],cut,need,taken,placed;unsigned long long lo,hi; };
__device__ unsigned key(float v) { unsigned bits=__float_as_uint(v);return bits&0x80000000u?~bits:bits|0x80000000u; }
__device__ unsigned sum(unsigned v,Shared &s) {
    unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
    for (unsigned d=16;d;d/=2) v+=__shfl_xor_sync(0xffffffffu,v,d);
    if (!lane) s.warp[warp]=v;__syncthreads();
    unsigned total=0;for (unsigned i=0;i<16;++i) total+=s.warp[i];__syncthreads();return total;
}
__device__ unsigned scan(unsigned v,Shared &s,unsigned &total) {
    unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
    for (unsigned d=1;d<32;d*=2) { unsigned other=__shfl_up_sync(0xffffffffu,v,d);if (lane>=d) v+=other; }
    if (lane==31) s.warp[warp]=v;__syncthreads();
    total=0;unsigned prior=0;for (unsigned i=0;i<16;++i) { if (i<warp) prior+=s.warp[i];total+=s.warp[i]; }
    __syncthreads();return v+prior;
}
__device__ bool begin(lie_cuda_qsa_select_args a,unsigned &end,unsigned &complete,const unsigned *global,const unsigned *upstream) {
    unsigned row=blockIdx.x,p0=*(const unsigned*)a.position.data;
    bool valid=p0<=a.context && a.rows<=a.context-p0;
    bool fault=(global && *global) || (upstream && upstream[row]);
    end=valid?p0+row+1:0;complete=end/a.ratio;
    if (!threadIdx.x) {
        ((unsigned*)a.status.data)[row]=(valid?0:LIE_QSA_POSITION_FAULT)|(fault?LIE_QSA_UPSTREAM_FAULT:0);
        ((int*)a.counts.data)[row]=valid && !fault && complete<=a.budget/a.ratio?(int)end:0;
        ((int*)a.sparse.data)[row]=0;
    }
    return valid && !fault && complete>a.budget/a.ratio;
}
__device__ void emit(unsigned k,bool valid,unsigned b,lie_cuda_qsa_select_args a,Shared &s) {
    unsigned equal=valid && k==s.cut,above=valid && k>s.cut,eq_total,chosen_total;
    unsigned eq_rank=scan(equal,s,eq_total)+s.taken;
    unsigned chosen=above || (equal && eq_rank<=s.need),place=scan(chosen,s,chosen_total)-1+s.placed;
    if (chosen) for (unsigned i=0;i<a.ratio;++i) ((int*)a.ids.data)[(size_t)blockIdx.x*(a.budget+a.ratio)+(size_t)place*a.ratio+i]=(int)(b*a.ratio+i);
    __syncthreads();if (!threadIdx.x) { s.taken+=eq_total;s.placed+=chosen_total; }__syncthreads();
}
__device__ void finish(lie_cuda_qsa_select_args a,unsigned end,unsigned complete) {
    unsigned t=threadIdx.x,tail=end-complete*a.ratio,row=blockIdx.x;
    if (t<tail) ((int*)a.ids.data)[(size_t)row*(a.budget+a.ratio)+a.budget+t]=(int)(complete*a.ratio+t);
    if (!t) { ((int*)a.counts.data)[row]=(int)(a.budget+tail);((int*)a.sparse.data)[row]=1; }
}
template<unsigned SLICES> __global__ __launch_bounds__(THREADS) void small(lie_cuda_qsa_select_args a,unsigned stride,const unsigned *global,const unsigned *upstream) {
    unsigned end,complete;if (!begin(a,end,complete,global,upstream)) return;__shared__ Shared s;
    unsigned keys[SLICES],bad=0,t=threadIdx.x;const float *scores=(const float*)a.scores.data+(size_t)blockIdx.x*stride;
#pragma unroll
    for (unsigned i=0;i<SLICES;++i) { unsigned at=i*THREADS+t;float v=at<complete?scores[at]:0;bad|=at<complete && !isfinite(v);keys[i]=at<complete?key(v):0; }
    if (sum(bad,s)) { if (!t) ((unsigned*)a.status.data)[blockIdx.x]=LIE_QSA_SCORE_FAULT;return; }
    if (!t) { s.lo=0;s.hi=0xffffffffull; }__syncthreads();
    for (unsigned round=0;round<33;++round) {
        unsigned long long mid=(s.lo+s.hi+1)/2;unsigned threshold=(unsigned)mid,n=0;
#pragma unroll
        for (unsigned i=0;i<SLICES;++i) n+=(i*THREADS+t<complete && keys[i]>=threshold);
        unsigned count=sum(n,s);if (!t) { if (count>=a.budget/a.ratio) s.lo=mid;else s.hi=mid-1; }__syncthreads();
    }
    unsigned above=0;
#pragma unroll
    for (unsigned i=0;i<SLICES;++i) above+=(i*THREADS+t<complete && keys[i]>(unsigned)s.lo);
    unsigned count=sum(above,s);if (!t) { s.cut=(unsigned)s.lo;s.need=a.budget/a.ratio-count;s.taken=s.placed=0; }__syncthreads();
#pragma unroll
    for (unsigned i=0;i<SLICES;++i) emit(keys[i],i*THREADS+t<complete,i*THREADS+t,a,s);
    finish(a,end,complete);
}
__global__ __launch_bounds__(THREADS) void tiled(lie_cuda_qsa_select_args a,unsigned stride,const unsigned *global,const unsigned *upstream) {
    unsigned end,complete;if (!begin(a,end,complete,global,upstream)) return;__shared__ Shared s;
    unsigned t=threadIdx.x;const float *scores=(const float*)a.scores.data+(size_t)blockIdx.x*stride;
    if (!t) { s.cut=0;s.need=a.budget/a.ratio; }__syncthreads();
    for (unsigned level=0;level<4;++level) {
        if (t<256) s.hist[t]=0;__syncthreads();unsigned shift=24-8*level,bad=0;
        for (unsigned tile=0;tile<complete;tile+=4096) {
#pragma unroll
            for (unsigned i=0;i<8;++i) {
                unsigned at=tile+i*THREADS+t;bool valid=at<complete;float v=valid?scores[at]:0;unsigned k=key(v);
                bad|=valid && !isfinite(v);bool match=valid && (!level || (k>>(shift+8))==s.cut);
                unsigned bin=match?((k>>shift)&255):256;
                unsigned peers=__match_any_sync(0xffffffffu,bin);
                if (match && t%32==(unsigned)(__ffs(peers)-1)) atomicAdd(s.hist+bin,__popc(peers));
            }
        }
        if (sum(bad,s)) { if (!t) ((unsigned*)a.status.data)[blockIdx.x]=LIE_QSA_SCORE_FAULT;return; }
        if (!t) {
            unsigned above=0,digit=255;for (;;) { if (above+s.hist[digit]>=s.need) break;above+=s.hist[digit];--digit; }
            s.need-=above;s.cut=(s.cut<<8)|digit;
        }
        __syncthreads();
    }
    if (!t) s.taken=s.placed=0;__syncthreads();
    for (unsigned at=0;at<complete;at+=THREADS) { unsigned b=at+t;emit(b<complete?key(scores[b]):0,b<complete,b,a,s); }
    finish(a,end,complete);
}
}
static lie_status enqueue(const lie_cuda_qsa_select_args *a,const unsigned *global,const unsigned *upstream,lie_error *e) {
    lie_cuda_qsa_select_sizes s;lie_status status=lie_cuda_qsa_select_validate(a,&s,e);if (status!=LIE_OK) return status;
    cudaStream_t stream=(cudaStream_t)a->stream;
    if (s.tiled) tiled<<<a->rows,THREADS,0,stream>>>(*a,s.blocks,global,upstream);
    else if (s.launch_blocks<=512) small<1><<<a->rows,THREADS,0,stream>>>(*a,s.blocks,global,upstream);
    else if (s.launch_blocks<=1024) small<2><<<a->rows,THREADS,0,stream>>>(*a,s.blocks,global,upstream);
    else if (s.launch_blocks<=2048) small<4><<<a->rows,THREADS,0,stream>>>(*a,s.blocks,global,upstream);
    else if (s.launch_blocks<=4096) small<8><<<a->rows,THREADS,0,stream>>>(*a,s.blocks,global,upstream);
    else if (s.launch_blocks<=8192) small<16><<<a->rows,THREADS,0,stream>>>(*a,s.blocks,global,upstream);
    else if (s.launch_blocks<=16384) small<32><<<a->rows,THREADS,0,stream>>>(*a,s.blocks,global,upstream);
    else small<64><<<a->rows,THREADS,0,stream>>>(*a,s.blocks,global,upstream);
    cudaError_t r=cudaGetLastError();if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA QSA selection failed: %s; drain stream",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}

extern "C" lie_status lie_cuda_qsa_select_enqueue(const lie_cuda_qsa_select_args *a,lie_error *e) {
    return enqueue(a,nullptr,nullptr,e);
}
extern "C" lie_status lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *a,lie_cuda_span global,lie_cuda_span rows,lie_error *e) {
    lie_status st=lie_cuda_qsa_select_guard_validate(a,global,rows,e);if (st!=LIE_OK) return st;
    return enqueue(a,(const unsigned*)global.data,(const unsigned*)rows.data,e);
}
