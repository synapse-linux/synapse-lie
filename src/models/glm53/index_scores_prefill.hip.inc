/* SPDX-License-Identifier: MIT */
/* Flash prefill index scores: eight waves each own one independent head and
 * share one original F16 pooled key. Map the original128-lane tree onto each32-lane
 * wave: first (p[l]+p[l+64])+(p[l+32]+p[l+96]), then offsets16..1.
 * Products must round before the additions, as in the original LDS store;
 * local contraction-off applies only to that first two-level reduction.
 * Thread0 retains the original ascending32 head/weight accumulator.
 * No query narrowing, WMMA, changed score order or extra global scratch. */
__global__ static void index_scores_prefill(float *scores,const __half *pool,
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
