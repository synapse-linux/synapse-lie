// SPDX-License-Identifier: MIT AND Apache-2.0
// Derived from qsa_score_query_compact.cuh; original scalar arithmetic retains
// TensorFold 191188075bca56a7c71074a79375eb4c1cb22e1c provenance and NOTICE.
// Only shuffle participation changes. Width16 still partitions independent key
// groups, with the exact same F32 addition order and per-key half-warp votes.
// All128 threads reach each shuffle: upstream/pool/position exits, row bounds
// and complete-group exits are CTA-uniform; channel/key validity never exits a
// lane. This invariant is required by the full membermask, not a new input
// assumption. No extra memory, dropped key, precision or causal-rule change.
#ifndef LIE_QSA_SCORE_QUERY_FULLWARP_CUH
#define LIE_QSA_SCORE_QUERY_FULLWARP_CUH
template<unsigned QUERY_TILE>
__global__ void score_query_fullwarp(lie_cuda_qsa_score_args a,unsigned stride,
                                const unsigned *upstream) {
    static_assert(QUERY_TILE==16||QUERY_TILE==32,
                  "Full-warp exact query reuse requires16/32 queries");
    const unsigned row0=blockIdx.x*QUERY_TILE,p0=*(const unsigned*)a.position.data;
    if(upstream && *upstream) {
        if(!threadIdx.x && !blockIdx.y)
#pragma unroll
            for(unsigned q=0;q<QUERY_TILE;++q)if(row0+q<a.rows)
                atomicOr((unsigned*)a.row_status.data+row0+q,LIE_QSA_POOL_UPSTREAM);
        return;
    }
    if(*(const unsigned*)a.pool_status.data)return;
    if(p0>a.context || a.rows>a.context-p0) {
        if(!threadIdx.x && !blockIdx.y)
#pragma unroll
            for(unsigned q=0;q<QUERY_TILE;++q)if(row0+q<a.rows)
                atomicOr((unsigned*)a.row_status.data+row0+q,LIE_QSA_POOL_POSITION);
        return;
    }
    unsigned last=row0+QUERY_TILE;if(last>a.rows)last=a.rows;
    const unsigned complete_max=(p0+last)/4;
    if(complete_max<=a.budget/4 || blockIdx.y*64>=complete_max)return;
    const unsigned t=threadIdx.x,b=blockIdx.y*64+t/16,lane=t%16;
    const unsigned mask=t%32<16?0x0000ffffu:0xffff0000u;
    unsigned short key[8][8];bool key_bad[8]={false};
#pragma unroll
    for(unsigned r=0;r<8;++r) {
        const unsigned block=b+r*8;
        uint4 input=block<complete_max?
            load8((const bf16*)a.pooled.data+(size_t)block*128+lane*8):
            make_uint4(0,0,0,0);
#pragma unroll
        for(unsigned i=0;i<8;++i) {
            key[r][i]=component_bits(input,i);
            key_bad[r]|=!finite_bits(key[r][i]);
        }
    }
#pragma unroll 1
    for(unsigned q=0;q<QUERY_TILE;++q) {
        const unsigned row=row0+q;
        if(row>=a.rows)continue;
        const unsigned complete=(p0+row+1)/4;
        if(complete<=a.budget/4 || blockIdx.y*64>=complete)continue;
        float total[8]={0};bool bad[8];
#pragma unroll
        for(unsigned r=0;r<8;++r)bad[r]=key_bad[r];
#pragma unroll
        for(unsigned h=0;h<4;++h) {
            const uint4 input=load8((const bf16*)a.queries.data+
                                   ((size_t)row*4+h)*128+lane*8);
            unsigned short query[8];bool query_bad=false;
#pragma unroll
            for(unsigned i=0;i<8;++i) {
                query[i]=component_bits(input,i);query_bad|=!finite_bits(query[i]);
            }
#pragma unroll
            for(unsigned r=0;r<8;++r) {
                float dot=__fmul_rn(__bfloat162float(__ushort_as_bfloat16(key[r][1])),
                                   __bfloat162float(__ushort_as_bfloat16(query[1])));
                dot=score_fma(key[r][0],query[0],dot);bad[r]|=query_bad;
#pragma unroll
                for(unsigned i=2;i<8;++i)dot=score_fma(key[r][i],query[i],dot);
                for(unsigned step=8;step;step/=2)
                    dot=__fadd_rn(dot,__shfl_xor_sync(0xffffffffu,dot,step,16));
                bad[r]|=!isfinite(dot);total[r]=__fadd_rn(total[r],fmaxf(dot,0.0f));
            }
        }
#pragma unroll
        for(unsigned r=0;r<8;++r) {
            const float result=full_div(total[r],11.31370830535888671875f);
            bad[r]|=!isfinite(result);
            const bool invalid=__any_sync(mask,bad[r]);
            if(!lane && b+r*8<complete) {
                if(invalid)atomicOr((unsigned*)a.row_status.data+row,LIE_QSA_DOT_NUMERIC);
                else ((float*)a.scores.data)[(size_t)row*stride+b+r*8]=result;
            }
        }
    }
}
#endif
