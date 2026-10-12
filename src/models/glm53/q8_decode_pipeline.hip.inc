/* SPDX-License-Identifier: MIT */
/* Original Q8_0/Q8_1 reader with two independent K groups per iteration. Adapt the
 * load/compute overlap of Kyojin's pinned INT8 GEMV, not its EXL3 decoder.
 * Each wave retains the original eight-block stride and reduction order.
 * One row wave per CTA; no LDS, weight copy or new activation packing. */
struct Q8DecodeStage {
    int weights[2], input[2];
    __half weight_scale, input_scale;
};
static __device__ __forceinline__ Q8DecodeStage q8_decode_load(
    const block_q8_0 *w,const block_q8_1 *x,int part) {
    Q8DecodeStage s;
#pragma unroll
    for(int i=0;i<2;++i) {
        s.weights[i]=get_int_b2(w->qs,part+i);
        s.input[i]=get_int_b4(x->qs,part+i);
    }
    s.weight_scale=w->d;
    s.input_scale=__low2half(x->ds);
    return s;
}
static __device__ __forceinline__ float q8_decode_dot(const Q8DecodeStage &s) {
    return vec_dot_q8_0_q8_1_impl<float,2>(s.weights,s.input,
        __half2float(s.weight_scale),__half2float(s.input_scale));
}
template<unsigned Columns> __launch_bounds__(32,1) static __global__
void q8_decode_pipeline(const block_q8_0 *__restrict__ weights,
    const block_q8_1 *__restrict__ input,float *__restrict__ output,
    uint32_t rows) {
    static_assert(Columns>=2048 && Columns%256==0);
    constexpr unsigned blocks=Columns/32;
    const unsigned row=blockIdx.x;
    if(row>=rows)return;
    const unsigned lane=threadIdx.x%32;
    const int part=2*(lane%4);
    const block_q8_0 *w=weights+static_cast<size_t>(row)*blocks+lane/4;
    const block_q8_1 *x=input+lane/4;
    float sum=0.0f;
    // Issue both groups' integer/half loads before converting scales or
    // consuming either dot. Keep the two original additions in their order.
    // Fixed admitted K is divisible by 512, so the second group is in bounds.
#pragma unroll 1
    for(unsigned group=0;group<blocks;group+=16) {
        const Q8DecodeStage first=q8_decode_load(w,x,part);
        const Q8DecodeStage second=q8_decode_load(w+8,x+8,part);
        sum+=q8_decode_dot(first);
        sum+=q8_decode_dot(second);
        w+=16;x+=16;
    }
    sum=warp_reduce_sum<32>(sum);
    if(lane==0)output[row]=isfinite(sum)?sum:0.0f;
}

/* Decode-only Kyojin scheduling trial for selected original-Q8 shapes.
 * Keep original Q8_0/Q8_1 arithmetic and accumulation order, but make three
 * independent eight-block groups available before consuming them. K=4096
 * has five 24-block iterations plus an eight-block tail; the long shapes
 * reuse the same ordered loop with a bounded tail. */
template<unsigned Columns> __launch_bounds__(32,1) static __global__
void q8_decode_pipeline_triple(const block_q8_0 *__restrict__ weights,
    const block_q8_1 *__restrict__ input,float *__restrict__ output,
    uint32_t rows) {
    static_assert(Columns==4096 || Columns==8192 || Columns==16384);
    constexpr unsigned blocks=Columns/32;
    const unsigned row=blockIdx.x;
    if(row>=rows)return;
    const unsigned lane=threadIdx.x%32;
    const int part=2*(lane%4);
    const block_q8_0 *w=weights+static_cast<size_t>(row)*blocks+lane/4;
    const block_q8_1 *x=input+lane/4;
    float sum=0.0f;
    unsigned group=0;
#pragma unroll 1
    for(;group+24<=blocks;group+=24) {
        const Q8DecodeStage first=q8_decode_load(w,x,part);
        const Q8DecodeStage second=q8_decode_load(w+8,x+8,part);
        const Q8DecodeStage third=q8_decode_load(w+16,x+16,part);
        sum+=q8_decode_dot(first);
        sum+=q8_decode_dot(second);
        sum+=q8_decode_dot(third);
        w+=24;x+=24;
    }
    for(;group<blocks;group+=8) {
        const Q8DecodeStage stage=q8_decode_load(w,x,part);
        sum+=q8_decode_dot(stage);
        w+=8;x+=8;
    }
    sum=warp_reduce_sum<32>(sum);
    if(lane==0)output[row]=isfinite(sum)?sum:0.0f;
}
