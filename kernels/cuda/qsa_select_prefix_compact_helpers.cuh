// SPDX-License-Identifier: MIT AND Apache-2.0
// Selected helpers copied literally from qsa_select.cu in this repository.
// CUDA selection derives from TensorFold191188075b and MiaAI c506d4c149;
// long-tile dispatch follows17c73e189f. Retain qsa_select.cu provenance and
// third_party/{TensorFold-LICENSE,MiaAI-TensorFold-LICENSE,tensorfold-v061-path}.
// This isolated module never recompiles/replaces a retained reference body.
#ifndef LIE_QSA_SELECT_PREFIX_COMPACT_HELPERS_CUH
#define LIE_QSA_SELECT_PREFIX_COMPACT_HELPERS_CUH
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
template<unsigned RATIO,unsigned TOP> __device__ void finish(lie_cuda_qsa_select_args a,unsigned end,unsigned complete) {
    const unsigned ratio=RATIO?RATIO:a.ratio,top=TOP?TOP:a.budget/ratio,budget=top*ratio,idw=budget+ratio;
    unsigned t=threadIdx.x,tail=end-complete*ratio,row=blockIdx.x;
    if (t<tail) ((int*)a.ids.data)[(size_t)row*idw+budget+t]=(int)(complete*ratio+t);
    if (!t) { ((int*)a.counts.data)[row]=(int)(budget+tail);((int*)a.sparse.data)[row]=1; }
}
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
#endif
