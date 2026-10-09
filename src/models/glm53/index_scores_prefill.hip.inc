/* SPDX-License-Identifier: MIT */
/* Flash prefill index scores: eight waves each own one independent head and
 * share one original F16 pooled key. Map the original128-lane tree onto each32-lane
 * wave: first (p[l]+p[l+64])+(p[l+32]+p[l+96]), then offsets16..1.
 * Products must round before the additions, as in the original LDS store;
 * local contraction-off applies only to that first two-level reduction.
 * Thread0 retains the original ascending32 head/weight accumulator.
 * No query narrowing, WMMA, changed score order or extra global scratch. */
[[maybe_unused]] __global__ static void index_scores_prefill(float *scores,const __half *pool,
    const float *q,const float *weights,unsigned position,unsigned score_stride) {
    unsigned t=blockIdx.y,visible=position+t+1,row=blockIdx.x,tid=threadIdx.x;
    if(visible<=2048 || row>=visible/4)return;
    scores+=(size_t)t*score_stride;q+=(size_t)t*4096;weights+=(size_t)t*32;
    unsigned lane=tid&31,wave=tid>>5;
    __shared__ float key[128],head_dot[32];
    if(tid<128)key[tid]=__half2float(pool[(size_t)row*128+tid]);
    __syncthreads();
    for(unsigned h=wave;h<32;h+=8) {
        float dot;
        {
#pragma clang fp contract(off)
            float p0=q[h*128+lane]*key[lane];
            float p64=q[h*128+lane+64]*key[lane+64];
            float p32=q[h*128+lane+32]*key[lane+32];
            float p96=q[h*128+lane+96]*key[lane+96];
            dot=(p0+p64)+(p32+p96);
        }
        for(unsigned offset=16;offset;offset>>=1)
            dot+=__shfl_down(dot,offset,32);
        if(!lane)head_dot[h]=dot;
    }
    __syncthreads();
    if(!tid) {
        float score=0;
        for(unsigned h=0;h<32;++h)score+=fmaxf(head_dot[h]/64,0)*weights[h];
        scores[row]=score;
    }
}

#if LIE_GLM53_INDEX_ROW4
/* Four neighboring pool rows share one query/head traversal. Each row keeps
 * the same F32 product and reduction order as index_scores_prefill; only
 * key loads and CTA scheduling differ. This candidate is default-OFF until
 * full score/ID equality and original-model rate are measured. */
__global__ static void index_scores_prefill_row4(float *scores,
    const __half *pool,const float *q,const float *weights,
    unsigned position,unsigned score_stride) {
    unsigned t=blockIdx.y,visible=position+t+1,row0=blockIdx.x*4,tid=threadIdx.x;
    unsigned rows=visible/4;
    if(visible<=2048 || row0>=rows)return;
    scores+=(size_t)t*score_stride;q+=(size_t)t*4096;weights+=(size_t)t*32;
    unsigned lane=tid&31,wave=tid>>5;
    __shared__ float key[4][128],head_dot[4][32];
    if(tid<128) {
#pragma unroll
        for(unsigned r=0;r<4;++r)
            if(row0+r<rows)key[r][tid]=__half2float(pool[(size_t)(row0+r)*128+tid]);
    }
    __syncthreads();
    for(unsigned h=wave;h<32;h+=8) {
        float q0=q[h*128+lane],q64=q[h*128+lane+64];
        float q32=q[h*128+lane+32],q96=q[h*128+lane+96];
#pragma clang loop unroll(disable)
        for(unsigned r=0;r<4;++r)if(row0+r<rows) {
            float dot;
            {
#pragma clang fp contract(off)
                float p0=q0*key[r][lane];
                float p64=q64*key[r][lane+64];
                float p32=q32*key[r][lane+32];
                float p96=q96*key[r][lane+96];
                dot=(p0+p64)+(p32+p96);
            }
            for(unsigned offset=16;offset;offset>>=1)
                dot+=__shfl_down(dot,offset,32);
            if(!lane)head_dot[r][h]=dot;
        }
    }
    __syncthreads();
    if(!tid) {
#pragma unroll
        for(unsigned r=0;r<4;++r)if(row0+r<rows) {
            float score=0;
            for(unsigned h=0;h<32;++h)score+=fmaxf(head_dot[r][h]/64,0)*weights[h];
            scores[row0+r]=score;
        }
    }
}
#endif
