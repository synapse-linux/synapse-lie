// SPDX-License-Identifier: MIT AND Apache-2.0
// Original Q8_0 shared-expert adaptation of the Spark grouped register prefill.
// TensorFold numerical provenance is recorded in qwen4exp_expert_decode.cuh.
// Included after the routed prefill async-copy helpers, inside its namespace.
#pragma once

/* One K64 tile contains two original34-byte groups. Each transient36-byte
 * group keeps its F16 header and a bounded aligned4-byte payload copy. Tags
 * at72/73 distinguish the two possible original source alignments. The88-byte
 * routed staging stride is sufficient; original resident bytes never change. */
template<int BN,int THREADS>
__device__ __forceinline__ void queue_shared_q8_tile(
    const uint8_t *weights,uint32_t logical_k,uint32_t n0,uint32_t output_rows,
    uint32_t tile,uint8_t *destination,int tid) {
    const uint64_t row_bytes=(uint64_t)(logical_k/32u)*34u;
    for(int at=tid;at<BN*16;at+=THREADS) {
        const unsigned row=(unsigned)at/16u,group=((unsigned)at%16u)/8u,chunk=(unsigned)at%8u;
        const bool valid=n0+row<output_rows&&tile*2u+group<logical_k/32u;
        const uint8_t *source=weights;
        if(valid)source+=(uint64_t)(n0+row)*row_bytes+(uint64_t)(tile*2u+group)*34u;
        const uint8_t *zero_source=(const uint8_t *)(((uintptr_t)weights+3u)&~(uintptr_t)3u);
        uint8_t *target=destination+(size_t)row*PREFILL_WEIGHT_STRIDE+group*36u;
        if(valid&&((uintptr_t)source&3u)==2u) {
            async_copy_4(target+4u+chunk*4u,source+2u+chunk*4u,4);
            if(!chunk) {
                *reinterpret_cast<unsigned short *>(target)=
                    __ldg(reinterpret_cast<const unsigned short *>(source));
                destination[(size_t)row*PREFILL_WEIGHT_STRIDE+72u+group]=4u;
            }
        } else {
            async_copy_4(target+chunk*4u,valid?source+chunk*4u:zero_source,valid?4:0);
            if(!chunk) {
                if(valid)*reinterpret_cast<unsigned short *>(target+32u)=
                    __ldg(reinterpret_cast<const unsigned short *>(source+32u));
                destination[(size_t)row*PREFILL_WEIGHT_STRIDE+72u+group]=2u;
            }
        }
    }
}
__device__ __forceinline__ float shared_q8_value(const uint8_t *row,unsigned k) {
    const uint8_t *block=row+(uint64_t)(k/32u)*34u;
    return __fmul_rn(__half2float(*reinterpret_cast<const __half *>(block)),
        (float)(int8_t)block[2u+(k&31u)]);
}

/* A whole shared route item uses the same swizzled BF16 activation fragments,
 * M16/N8 register MMA and scatter epilogue as the routed experts. Its two K64
 * encoded stages advance together with activation stages. No materialized
 * gate/up logits, activation copy or shared-down packing kernel is required. */
template<bool PIPELINED,int BM,int BN,bool GATE>
__device__ __forceinline__ void shared_q8_prefill(
    const __nv_bfloat16 *x,const uint8_t *w0,const uint8_t *w1,
    void *output,const uint32_t *route,const uint32_t *active,unsigned active_rows,
    unsigned logical_k,unsigned input_stride,unsigned top_k,unsigned input_per_route,
    unsigned output_rows,unsigned out_first,unsigned output_bf16,float limit,
    unsigned char *shared_bytes) {
    constexpr int WM=BM==64&&BN==128?2:1,WN=4,THREADS=WM*WN*32;
    constexpr int MT=BM/WM/16,NT=BN/WN/8,MATRICES=GATE?2:1;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,wm=warp/WN,wn=warp%WN;
    __nv_bfloat16 *sx=reinterpret_cast<__nv_bfloat16 *>(shared_bytes);
    constexpr int XSTAGES=PIPELINED?PREFILL_STAGES:1;
    uint8_t *compressed=reinterpret_cast<uint8_t *>(sx+XSTAGES*BM*PREFILL_K);
    lie_spark_decode::tile16<true,NT> acc[MATRICES][MT];
    for(int m=0;m<MATRICES;++m)for(int mi=0;mi<MT;++mi)acc[m][mi].clear();
    const unsigned tiles=(logical_k+PREFILL_K-1u)/PREFILL_K;
    int next=0,queued=0;
    auto queue=[&](unsigned tile) {
        const unsigned stage=tile%PREFILL_WEIGHT_STAGES;
        queue_route_x_tile_uncommitted<BM,THREADS>(x,sx+(size_t)stage*BM*PREFILL_K,
            route,active,logical_k,input_stride,top_k,input_per_route,tile*PREFILL_K,tid);
        for(int m=0;m<MATRICES;++m)
            queue_shared_q8_tile<BN,THREADS>(m?w1:w0,logical_k,out_first,output_rows,tile,
                compressed+((size_t)m*PREFILL_WEIGHT_STAGES+stage)*BN*PREFILL_WEIGHT_STRIDE,tid);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if constexpr(PIPELINED)for(;next<2&&next<(int)tiles;++next) {queue((unsigned)next);++queued;}
    for(unsigned tile=0;tile<tiles;++tile) {
        const unsigned k0=tile*PREFILL_K,stage=PIPELINED?tile%PREFILL_WEIGHT_STAGES:0u;
        __nv_bfloat16 *x_tile=sx+(size_t)stage*BM*PREFILL_K;
        if constexpr(PIPELINED)wait_route_x_groups(queued);
        else for(int at=tid;at<BM*PREFILL_K;at+=THREADS) {
            const unsigned r=(unsigned)at/PREFILL_K,k=k0+(unsigned)at%PREFILL_K;
            const unsigned input_row=input_per_route?route[r]:route[r]/top_k;
            x_tile[lie_spark_decode::activation_at<true>((int)r,at%PREFILL_K)]=
                active[r]&&k<logical_k?x[(uint64_t)input_row*input_stride+k]:__float2bfloat16_rn(0.f);
        }
        __syncthreads();
        for(int kb=0;kb<PREFILL_K;kb+=16)for(int m=0;m<MATRICES;++m) {
            auto source=[&](int nr,int kc) {
                const unsigned row=(unsigned)(wn*(BN/WN)+nr),k=k0+(unsigned)kc;
                if(out_first+row>=output_rows||k>=logical_k)return 0.f;
                if constexpr(PIPELINED) {
                    const uint8_t *encoded=compressed+
                        (((size_t)m*PREFILL_WEIGHT_STAGES+stage)*BN+row)*PREFILL_WEIGHT_STRIDE;
                    const unsigned group=(unsigned)kc/32u;
                    const uint8_t *block=encoded+group*36u;
                    return __fmul_rn(__half2float(*reinterpret_cast<const __half *>(block)),
                        (float)(int8_t)block[encoded[72u+group]+((unsigned)kc&31u)]);
                } else return shared_q8_value((m?w1:w0)+
                    (uint64_t)(out_first+row)*(logical_k/32u)*34u,k);
            };
            const auto fragment=lie_spark_decode::tile16<true,NT>::template decode_source<1>(source,kb);
            #pragma unroll
            for(int mi=0;mi<MT;++mi)if((unsigned)(wm*(BM/WM)+mi*16)<active_rows) {
                uint32_t a[4];
                lie_spark_decode::tile16<true,NT>::load_activation_swizzled(
                    a,x_tile+(wm*(BM/WM)+mi*16)*PREFILL_K,kb);
                acc[m][mi].multiply_fragment(a,fragment);
            }
        }
        __syncthreads();
        if constexpr(PIPELINED) {
            --queued;
            if(next<(int)tiles) {queue((unsigned)next);++next;++queued;}
        }
    }
    for(int mi=0;mi<MT;++mi)if((unsigned)(wm*(BM/WM)+mi*16)<active_rows)
        #pragma unroll
        for(int j=0;j<NT;++j)
            #pragma unroll
            for(int h=0;h<2;++h) {
                const unsigned r=(unsigned)(wm*(BM/WM)+mi*16+(lane>>2)+h*8);
                const unsigned col=out_first+(unsigned)(wn*(BN/WN)+j*8+(lane&3)*2);
                #pragma unroll
                for(int v=0;v<2;++v)if(active[r]&&col+(unsigned)v<output_rows) {
                    const size_t at=(size_t)route[r]*output_rows+col+v;
                    float value=acc[0][mi].acc[j][2*h+v];
                    if constexpr(GATE)value=swiglu(value,acc[1][mi].acc[j][2*h+v],limit);
                    if(GATE||output_bf16)((__nv_bfloat16 *)output)[at]=__float2bfloat16_rn(value);
                    else ((float *)output)[at]=value;
                }
            }
}
