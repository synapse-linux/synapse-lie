// SPDX-License-Identifier: MIT AND Apache-2.0
// Shared private helpers lifted byte-for-byte from qwen4exp_q2_experts.cu.
// Included inside its caller's private namespace after the same CUDA headers.
constexpr int PREFILL_M=16,PREFILL_N=64,PREFILL_K=64,PREFILL_WARPS=4,PREFILL_THREADS=128;
constexpr int PREFILL_STAGES=3;
constexpr int PREFILL_WEIGHT_STAGES=2,PREFILL_WEIGHT_STRIDE=88;

__device__ __forceinline__ void async_copy_16(void *destination,const void *source,
                                               int valid_bytes) {
    const unsigned shared=(unsigned)__cvta_generic_to_shared(destination);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::
        "r"(shared),"l"(source),"r"(valid_bytes) : "memory");
}

__device__ __forceinline__ void async_copy_4(void *destination,const void *source,
                                              int valid_bytes) {
    const unsigned shared=(unsigned)__cvta_generic_to_shared(destination);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::
        "r"(shared),"l"(source),"r"(valid_bytes) : "memory");
}

__device__ __forceinline__ void wait_route_x_groups(int queued) {
    if(queued>=3)asm volatile("cp.async.wait_group 2;" ::: "memory");
    else if(queued==2)asm volatile("cp.async.wait_group 1;" ::: "memory");
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
}

template<int BM=PREFILL_M,int THREADS=PREFILL_THREADS,int TILE_K=PREFILL_K>
__device__ __forceinline__ void queue_route_x_tile_uncommitted(
    const __nv_bfloat16 *x,__nv_bfloat16 *destination,const uint32_t *route,
    const uint32_t *active,uint32_t logical_k,uint32_t input_stride,
    uint32_t top_k,uint32_t input_per_route,uint32_t k0,int tid) {
    for(int at=tid;at<BM*TILE_K/8;at+=THREADS) {
        const uint32_t r=(uint32_t)at/(TILE_K/8);
        const uint32_t col=k0+((uint32_t)at%(TILE_K/8))*8u;
        const bool valid=active[r]&&col<logical_k;
        const uint32_t input_row=input_per_route?route[r]:route[r]/top_k;
        const __nv_bfloat16 *source=valid?
            x+(uint64_t)input_row*input_stride+col:x;
        const uint32_t remaining=valid?logical_k-col:0u;
        const int bytes=(int)(remaining>=8u?16u:remaining*2u);
        async_copy_16(destination+lie_spark_decode::activation_at<true>((int)r,(int)(col-k0),TILE_K),source,bytes);
    }
}

#if defined(LIE_IQ2_ROW_CACHE_X_ADDRESS) && LIE_IQ2_ROW_CACHE_X_ADDRESS
// Private IQ2 large-row producer. Offsets are computed once after route
// binding; copy geometry, zero fill and commit/wait ownership stay original.
template<int BM,int THREADS,int TILE_K>
__device__ __forceinline__ void queue_route_x_cached_address_uncommitted(
    const __nv_bfloat16 *x,__nv_bfloat16 *destination,const uint64_t *offsets,
    const uint32_t *active,uint32_t logical_k,uint32_t k0,int tid) {
    for(int at=tid;at<BM*TILE_K/8;at+=THREADS) {
        const uint32_t r=(uint32_t)at/(TILE_K/8);
        const uint32_t col=k0+((uint32_t)at%(TILE_K/8))*8u;
        const bool valid=active[r]&&col<logical_k;
        const __nv_bfloat16 *source=valid?x+offsets[r]+col:x;
        const uint32_t remaining=valid?logical_k-col:0u;
        const int bytes=(int)(remaining>=8u?16u:remaining*2u);
        async_copy_16(destination+lie_spark_decode::activation_at<true>(
            (int)r,(int)(col-k0),TILE_K),source,bytes);
    }
}
#endif

__device__ __forceinline__ void queue_route_x_tile(
    const __nv_bfloat16 *x,__nv_bfloat16 *destination,const uint32_t *route,
    const uint32_t *active,uint32_t logical_k,uint32_t input_stride,
    uint32_t top_k,uint32_t input_per_route,uint32_t k0,int tid) {
    queue_route_x_tile_uncommitted(x,destination,route,active,logical_k,
        input_stride,top_k,input_per_route,k0,tid);
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ uint32_t load_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}

__device__ __forceinline__ lie_qwen4exp_quant::value iq2_xxs_quant_parts(
    const uint8_t *scale_bytes,const uint8_t *payload,uint32_t local) {
    const uint32_t group = local >> 5u;
    const uint32_t in_group = local & 31u;
    const uint32_t sub = in_group >> 3u;
    const uint32_t lane = in_group & 7u;
    const uint8_t *qs = payload + group * 8u;
    const uint8_t code = qs[sub];
    const uint32_t aux = load_u32(qs + 4u);
    const uint32_t sign7 = (aux >> (7u * sub)) & 127u;
    const uint32_t signs = sign7 ^ ((__popc(sign7) & 1u) << 7u);
    const uint32_t magnitude =
        (uint32_t)((__ldg(lie_qwen4exp_iq2xxs_grid+code) >> (8u * lane)) & 255u);
    const float d = __half2float(*reinterpret_cast<const __half *>(scale_bytes));
    const float scale = (float)((aux >> 27u) | 1u) * 0.125f;
    const float signed_magnitude = (signs & (1u << lane)) ? -(float)magnitude : (float)magnitude;
    return {signed_magnitude,d*scale,0.f};
}

__device__ __forceinline__ float iq2_xxs_value_parts(
    const uint8_t *scale,const uint8_t *payload,uint32_t local) {
    return iq2_xxs_quant_parts(scale,payload,local).weight();
}

__device__ __forceinline__ float iq2_xxs_value(const uint8_t *row,uint32_t k) {
    const uint32_t block_index=k>>8u;
    const uint8_t *block=row+(uint64_t)block_index*66u;
    return iq2_xxs_value_parts(block,block+2u,k&255u);
}

__device__ __forceinline__ lie_qwen4exp_quant::value q2_k_quant(const uint8_t *row, uint32_t k) {
    const uint32_t block_index = k >> 8u;
    const uint32_t local = k & 255u;
    const uint32_t chunk = local >> 7u;
    const uint32_t within = local & 127u;
    const uint32_t group = within >> 4u;
    const uint32_t shift = (group >> 1u) * 2u;
    const uint32_t side = group & 1u;
    const uint32_t q_index = chunk * 32u + side * 16u + (within & 15u);
    const uint8_t *block = row + (uint64_t)block_index * 84u;
    const uint8_t scale = block[group + chunk * 8u];
    const uint8_t q = (block[16u + q_index] >> shift) & 3u;
    const float d = __half2float(*reinterpret_cast<const __half *>(block + 80u));
    const float dmin = __half2float(*reinterpret_cast<const __half *>(block + 82u));
    return {(float)q,d*(float)(scale&15u),-dmin*(float)(scale>>4u)};
}

__device__ __forceinline__ float q2_k_value(const uint8_t *row,uint32_t k) {
    return q2_k_quant(row,k).weight();
}

__device__ __forceinline__ float expert_weight_value(const uint8_t *row,
                                                       uint32_t weight_type,
                                                       uint32_t k) {
    return weight_type == LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS
        ? iq2_xxs_value(row,k) : q2_k_value(row,k);
}



template<int WIDTH=PREFILL_N,int THREADS=PREFILL_THREADS>
__device__ __forceinline__ void queue_expert_block_tile_uncommitted(
    const uint8_t *weights,uint64_t row_bytes,uint32_t weight_type,
    uint32_t n0,uint32_t output_rows,uint32_t block_index,
    uint8_t *destination,uint32_t stage,int tid) {
    const uint32_t block_bytes=weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS?66u:84u;
    const uint32_t chunks=block_bytes/4u;
    const uint64_t expert_bytes=(uint64_t)WIDTH*PREFILL_WEIGHT_STRIDE;
    const uint8_t *zero_source=reinterpret_cast<const uint8_t *>(
        ((uintptr_t)weights+3u)&~(uintptr_t)3u);
    uint8_t *weight_stage=destination+(uint64_t)stage*expert_bytes;
    for(int at=tid;at<WIDTH*(int)chunks;at+=THREADS) {
        const uint32_t row_offset=(uint32_t)at/chunks;
        const uint32_t chunk=(uint32_t)at%chunks;
        const uint32_t row=n0+row_offset;
        const bool valid=row<output_rows;
        const uint8_t *source=valid?
            weights+(uint64_t)row*row_bytes+(uint64_t)block_index*block_bytes:weights;
        uint8_t *target=weight_stage+(size_t)row_offset*PREFILL_WEIGHT_STRIDE;
        if(weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS) {
            if(valid&&(((uintptr_t)source&3u)==2u)) {
                async_copy_4(target+4u+chunk*4u,source+2u+chunk*4u,4);
                if(chunk==0u) {
                    target[0]=source[0];target[1]=source[1];
                    target[68]=4u;
                }
            } else {
                async_copy_4(target+chunk*4u,valid?source+chunk*4u:zero_source,
                    valid?4:0);
                if(valid&&chunk==0u) {
                    target[64]=source[64];target[65]=source[65];
                    target[68]=2u;
                }
            }
        } else {
            async_copy_4(target+chunk*4u,valid?source+chunk*4u:zero_source,
                valid?4:0);
        }
    }
}

/* SP02's 32-row tile is a direct IQ2 adaptation of the Spark Geo fragment.
 * One 16-byte cp.async copies adjacent lanes' two 8-byte source groups. */
template<int BN,int THREADS>
__device__ __forceinline__ void queue_packed_iq2_pair_block_uncommitted(
    const uint8_t *expert,uint32_t blocks_k,uint32_t block_index,
    uint32_t out_first,uint32_t output_rows,uint8_t *destination,
    uint32_t stage,int tid,uint32_t source_tile_bytes) {
    constexpr uint32_t tile_bytes=4224u,copy_bytes=(BN/32u)*tile_bytes;
    uint8_t *target=destination+(size_t)stage*copy_bytes;
    for(uint32_t at=(uint32_t)tid;at<copy_bytes/16u;at+=THREADS) {
        const uint32_t row_tile=at/(tile_bytes/16u);
        const uint32_t offset=(at%(tile_bytes/16u))*16u;
        const uint32_t first=out_first+row_tile*32u;
        const bool valid=first<output_rows;
        const uint8_t *source=valid?
            expert+((uint64_t)(first/32u)*blocks_k+block_index)*source_tile_bytes+offset:expert;
        async_copy_16(target+at*16u,source,valid?16:0);
    }
}

template<int BN,int THREADS,bool COMPACT_TAIL=false>
__device__ __forceinline__ void queue_packed_q2_down_block_uncommitted(
    const uint8_t *expert,uint32_t blocks_k,uint32_t block_index,
    uint32_t out_first,uint32_t output_rows,uint8_t *destination,
    uint32_t stage,int tid) {
    constexpr uint32_t tile_bytes=2688u,copy_bytes=(BN/32u)*tile_bytes;
    uint8_t *target=destination+(size_t)stage*copy_bytes;
    if constexpr(COMPACT_TAIL) {
#if defined(LIE_Q2_PREFILL_N256) && LIE_Q2_PREFILL_N256
#if defined(LIE_Q2_PREFILL_N256_W16) && LIE_Q2_PREFILL_N256_W16
        static_assert(BN==256&&THREADS==512,
            "Private N256 W16 tail retains eight complete N32 copy tiles");
#else
        static_assert(BN==256&&THREADS==256,
            "Private N256 tail retains eight complete N32 copy tiles");
#endif
#elif defined(LIE_Q2_WIDE_COLUMNS) && LIE_Q2_WIDE_COLUMNS
        static_assert(BN==128&&THREADS==512,"Wide Q2 tail retains the complete N128 copy map");
#else
        static_assert(BN==128&&THREADS==256,"Compact Q2 tail requires the admitted full-column shape");
#endif
        if(block_index==LIE_SPARK_Q2_TAIL_BLOCK) {
            /* Logical K640 uses only the first K128 of physical block2.
             * Leave unused planes untouched; preserve both the source and
             * shared2688-byte row-tile stride and every async group. */
            for(uint32_t at=(uint32_t)tid;at<(BN/32u)*LIE_SPARK_Q2_TAIL_CHUNKS;at+=THREADS) {
                const uint32_t offset=lie_spark_q2_tail_offset(at);
                const uint32_t within=(at%LIE_SPARK_Q2_TAIL_CHUNKS)*16u;
                const uint32_t row_tile=at/LIE_SPARK_Q2_TAIL_CHUNKS;
                const uint32_t first=out_first+row_tile*32u;
                #if defined(LIE_Q2_FULL_OUTPUT_GRID) && LIE_Q2_FULL_OUTPUT_GRID
#if defined(LIE_Q2_PREFILL_N256) && LIE_Q2_PREFILL_N256
#if defined(LIE_Q2_PREFILL_N256_W16) && LIE_Q2_PREFILL_N256_W16
                static_assert(BN==256&&THREADS==512,"Complete private N256 W16 tail copy");
#else
                static_assert(BN==256&&THREADS==256,"Complete private N256 tail copy");
#endif
#else
                static_assert(BN==LIE_Q2_FULL_BN&&THREADS==256,"Complete native Q2 column copy");
#endif
                const bool valid=true;
#else
                const bool valid=first<output_rows;
#endif
                const uint8_t *source=valid?
                    expert+((uint64_t)(first/32u)*blocks_k+block_index)*tile_bytes+
                        within:expert;
                async_copy_16(target+offset,source,valid?16:0);
            }
            return;
        }
    }
    for(uint32_t at=(uint32_t)tid;at<copy_bytes/16u;at+=THREADS) {
        const uint32_t row_tile=at/(tile_bytes/16u);
        const uint32_t offset=(at%(tile_bytes/16u))*16u;
        const uint32_t first=out_first+row_tile*32u;
        #if defined(LIE_Q2_FULL_OUTPUT_GRID) && LIE_Q2_FULL_OUTPUT_GRID
#if defined(LIE_Q2_PREFILL_N256) && LIE_Q2_PREFILL_N256
#if defined(LIE_Q2_PREFILL_N256_W16) && LIE_Q2_PREFILL_N256_W16
                static_assert(BN==256&&THREADS==512,"Complete private N256 W16 column copy");
#else
                static_assert(BN==256&&THREADS==256,"Complete private N256 column copy");
#endif
#else
                static_assert(BN==LIE_Q2_FULL_BN&&THREADS==256,"Complete native Q2 column copy");
#endif
                const bool valid=true;
#else
                const bool valid=first<output_rows;
#endif
        const uint8_t *source=valid?
            expert+((uint64_t)(first/32u)*blocks_k+block_index)*tile_bytes+offset:expert;
        async_copy_16(target+at*16u,source,valid?16:0);
    }
}

template<int NT>
__device__ __forceinline__ lie_spark_decode::source_fragment<1,NT> decode_packed_q2_down(
    const uint8_t *stage,uint32_t out_first,uint32_t output_rows,
    uint32_t local_k,int wn,int lane) {
    lie_spark_decode::source_fragment<1,NT> result={};
    #pragma unroll
    for(int j=0;j<NT;++j) {
        const uint32_t row=(uint32_t)(wn*(NT*8)+j*8+(lane>>2));
        #if !defined(LIE_Q2_FULL_OUTPUT_GRID) || !LIE_Q2_FULL_OUTPUT_GRID
        if(out_first+row>=output_rows)continue;
#endif
        const uint8_t *tile=stage+(size_t)(row/32u)*2688u;
        const uint32_t r=row&31u,group=local_k/16u;
        const uint8_t *plane=tile+128u+group*160u;
        const uint32_t codes=*reinterpret_cast<const uint32_t *>(plane+32u+r*4u);
#if defined(LIE_Q2_CODE_WINDOW) && LIE_Q2_CODE_WINDOW
        const uint32_t code_window=lie_q2_code_window(codes,(uint32_t)lane);
#endif
        const uint32_t scale=plane[r];
        const uint32_t halves=*reinterpret_cast<const uint32_t *>(tile+r*4u);
        const float d=__half2float(__ushort_as_half((uint16_t)halves))*(float)(scale&15u);
        const float bias=-__half2float(__ushort_as_half((uint16_t)(halves>>16u)))*(float)(scale>>4u);
#if defined(LIE_SPARK_Q2_PREFILL_LANE_TABLE) && LIE_SPARK_Q2_PREFILL_LANE_TABLE
        if(output_rows==2560u) {
            /* Each group of four lanes owns one row and one K16 scale.
             * Reconstruct q=0..3 once, preserving the original FMA and BF16
             * rounding, then exchange the exact bits within that group.
             * Bounds remove whole four-lane groups, never individual peers. */
            const unsigned mask=__activemask();
            const unsigned value=__bfloat16_as_ushort(__float2bfloat16_rn(
                __fmaf_rn((float)(lane&3),d,bias)));
            #pragma unroll
            for(int v=0;v<4;++v) {
                const unsigned k=(unsigned)(lane&3)*2u+(v&1u)+(v>>1u)*8u;
                const unsigned code=(codes>>(k*2u))&3u;
                const unsigned bits=__shfl_sync(mask,value,code,4);
                result.b[j][0][v>>1u]|=bits<<((v&1u)*16u);
            }
            continue;
        }
#endif
#if defined(LIE_Q2_FRAGMENT_PAIR_RNE) && LIE_Q2_FRAGMENT_PAIR_RNE
        /* Same four original FP32 FMA results and independent RN-even BF16
         * values. Only delivery to the two MMA registers is paired. The
         * private native-Q2 module supplies the already qualified packer. */
        #pragma unroll
        for(int h=0;h<2;++h) {
            float values[2];
            #pragma unroll
            for(int v=0;v<2;++v) {
#if defined(LIE_Q2_CODE_WINDOW) && LIE_Q2_CODE_WINDOW
                const float q=(float)lie_q2_code_field(code_window,(uint32_t)(h*2+v));
#else
                const unsigned k=(unsigned)(lane&3)*2u+(unsigned)v+(unsigned)h*8u;
                const float q=(float)((codes>>(k*2u))&3u);
#endif
                values[v]=__fmaf_rn(q,d,bias);
            }
            result.b[j][0][h]=lie_iq2_pair_rne::pack(values[0],values[1]);
        }
#else
        #pragma unroll
        for(int v=0;v<4;++v) {
#if defined(LIE_Q2_CODE_WINDOW) && LIE_Q2_CODE_WINDOW
            const float q=(float)lie_q2_code_field(code_window,(uint32_t)v);
#else
            const unsigned k=(unsigned)(lane&3)*2u+(v&1u)+(v>>1u)*8u;
            const float q=(float)((codes>>(k*2u))&3u);
#endif
            const float weight=__fmaf_rn(q,d,bias);
            result.b[j][0][v>>1u]|=(uint32_t)__bfloat16_as_ushort(
                __float2bfloat16_rn(weight))<<((v&1u)*16u);
        }
#endif
    }
    return result;
}

#include "iq2_grid_pair_load.cuh"

template<int NT,bool GRID_U16=false>
__device__ __forceinline__ void decode_packed_iq2_pair(
    lie_spark_decode::source_fragment<1,NT> (&fragments)[2],
    const uint8_t *stage,uint32_t out_first,uint32_t output_rows,
    uint32_t local_k,int wn,int lane) {
    const uint32_t group=local_k/32u;
    const uint32_t within=local_k%32u+(uint32_t)(lane&3)*2u;
    const uint32_t sub=within/8u;
    const uint32_t byte=within%8u;
    #pragma unroll
    for(int j=0;j<NT;++j) {
        const uint32_t row=(uint32_t)(wn*(NT*8)+j*8+(lane>>2));
        if(out_first+row>=output_rows)continue;
        const uint32_t tile=row/32u,local_row=row%32u;
        const uint8_t *base=stage+(size_t)tile*4224u;
        #pragma unroll
        for(uint32_t matrix=0;matrix<2u;++matrix) {
            const uint8_t *payload=base+128u+((group*2u+matrix)*32u+local_row)*8u;
            const uint32_t codes=load_u32(payload),aux=load_u32(payload+4u);
            const uint32_t c0=(codes>>(sub*8u))&255u;
            const uint32_t c1=(codes>>((sub+1u)*8u))&255u;
            using Grid=std::conditional_t<GRID_U16,uint32_t,uint64_t>;
            const Grid v0=[&]() {
                if constexpr(GRID_U16)return load_iq2_grid_pair(c0,byte);
                else return __ldg(lie_qwen4exp_iq2xxs_grid+c0);
            }();
            const Grid v1=[&]() {
                if constexpr(GRID_U16)return load_iq2_grid_pair(c1,byte);
                else return __ldg(lie_qwen4exp_iq2xxs_grid+c1);
            }();
            const uint32_t sign0=(aux>>(7u*sub))&127u;
            const uint32_t sign1=(aux>>(7u*(sub+1u)))&127u;
            const uint32_t signs0=sign0^((__popc(sign0)&1u)<<7u);
            const uint32_t signs1=sign1^((__popc(sign1)&1u)<<7u);
            const uint16_t half=(uint16_t)base[(matrix*32u+local_row)*2u]|
                (uint16_t)((uint16_t)base[(matrix*32u+local_row)*2u+1u]<<8u);
            const float d=__half2float(__ushort_as_half(half));
            const float scale=d*((float)((aux>>27u)|1u)*0.125f);
            const Grid grids[2]={v0,v1};
            const uint32_t signs[2]={signs0,signs1};
            #pragma unroll
            for(int h=0;h<2;++h) {
                uint32_t word=0u;
                #pragma unroll
                for(int v=0;v<2;++v) {
                    const uint32_t lane_byte=byte+(uint32_t)v;
#if defined(LIE_SPARK_IQ2_PREFILL_MAG_U32) && LIE_SPARK_IQ2_PREFILL_MAG_U32
                    /* The U64 mask result is an exact byte. Narrow before the
                     * integer-to-float conversion so the compiler need not
                     * issue I2F.U64 for a value in0..255. No rounding, sign,
                     * scale, coefficient or accumulation change. */
                    const float mag=(float)(uint32_t)((grids[h]>>
                        ((GRID_U16?(uint32_t)v:lane_byte)*8u))&255u);
#else
                    const float mag=(float)((grids[h]>>(lane_byte*8u))&255u);
#endif
                    const float signed_mag=(signs[h]&(1u<<lane_byte))?-mag:mag;
                    const float weight=__fmaf_rn(signed_mag,scale,0.f);
                    word|=(uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(weight))<<(v*16);
                }
                fragments[matrix].b[j][0][h]=word;
            }
        }
    }
}

#if defined(LIE_SPARK_IQ2_PREFILL_GRID_BF16) && LIE_SPARK_IQ2_PREFILL_GRID_BF16
template<int NT,bool COFACTOR=false>
__device__ __forceinline__ void decode_packed_iq2_pair_bf16_grid(
    lie_spark_decode::source_fragment<1,NT> (&fragments)[2],
    const uint8_t *stage,uint32_t out_first,uint32_t output_rows,
    uint32_t local_k,int wn,int lane) {
    const uint32_t group=local_k/32u;
    const uint32_t within=local_k%32u+(uint32_t)(lane&3)*2u;
    const uint32_t sub=within/8u;
    const uint32_t byte=within%8u;
    #pragma unroll
    for(int j=0;j<NT;++j) {
        const uint32_t row=(uint32_t)(wn*(NT*8)+j*8+(lane>>2));
        if(out_first+row>=output_rows)continue;
        const uint32_t tile=row/32u,local_row=row%32u;
        const uint8_t *base=stage+(size_t)tile*4224u;
        #pragma unroll
        for(uint32_t matrix=0;matrix<2u;++matrix) {
            const uint8_t *payload=base+128u+((group*2u+matrix)*32u+local_row)*8u;
            const uint32_t codes=load_u32(payload),aux=load_u32(payload+4u);
            const uint32_t c0=(codes>>(sub*8u))&255u;
            const uint32_t c1=(codes>>((sub+1u)*8u))&255u;
            // Magnitudes8/25/43 are exactly representable as BF16. Two
            // native bit patterns arrive in one aligned U32, without I2F.
            const uint32_t v0=__ldg(lie_qwen4exp_iq2xxs_bf16_pairs+c0*4u+byte/2u);
            const uint32_t v1=__ldg(lie_qwen4exp_iq2xxs_bf16_pairs+c1*4u+byte/2u);
            const uint32_t sign0=(aux>>(7u*sub))&127u;
            const uint32_t sign1=(aux>>(7u*(sub+1u)))&127u;
            const uint32_t signs0=sign0^((__popc(sign0)&1u)<<7u);
            const uint32_t signs1=sign1^((__popc(sign1)&1u)<<7u);
            const uint16_t half=(uint16_t)base[(matrix*32u+local_row)*2u]|
                (uint16_t)((uint16_t)base[(matrix*32u+local_row)*2u+1u]<<8u);
            const float d=__half2float(__ushort_as_half(half));
            const float scale=d*((float)((aux>>27u)|1u)*0.125f);
            const uint32_t grids[2]={v0,v1};
            const uint32_t signs[2]={signs0,signs1};
            #pragma unroll
            for(int h=0;h<2;++h) {
                uint32_t word=0u;
                #pragma unroll
                for(int v=0;v<2;++v) {
                    const uint32_t lane_byte=byte+(uint32_t)v;
                    const uint32_t bits=((grids[h]>>(v*16u))&65535u)<<16u;
                    const float mag=__uint_as_float(bits);
                    const float signed_mag=(signs[h]&(1u<<lane_byte))?-mag:mag;
                    float weight;
#if LIE_SPARK_IQ2_PREFILL_COFACTOR_TABLE
                    if constexpr(COFACTOR)
                        weight=lie_iq2_cofactor::weight(d,half,aux,bits>>16u,
                            (signs[h]>>lane_byte)&1u);
                    else
#endif
                        weight=__fmaf_rn(signed_mag,scale,0.f);
                    word|=(uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(weight))<<(v*16);
                }
                fragments[matrix].b[j][0][h]=word;
            }
        }
    }
}

#endif

#if (defined(LIE_SPARK_IQ2_PREFILL_COEFFICIENTS) && LIE_SPARK_IQ2_PREFILL_COEFFICIENTS) || (defined(LIE_SPARK_IQ2_PREFILL_COEFFICIENT_SHUFFLE) && LIE_SPARK_IQ2_PREFILL_COEFFICIENT_SHUFFLE) || (defined(LIE_SPARK_IQ2_PREFILL_WIDE_COEFFICIENT_SHUFFLE) && LIE_SPARK_IQ2_PREFILL_WIDE_COEFFICIENT_SHUFFLE)
template<int NT,bool FULL_WARP=false>
__device__ __forceinline__ void decode_packed_iq2_pair_coefficients(
    lie_spark_decode::source_fragment<1,NT> (&fragments)[2],
    const uint8_t *stage,uint32_t out_first,uint32_t output_rows,
    uint32_t local_k,int wn,int lane) {
    const uint32_t group=local_k/32u;
    const uint32_t within=local_k%32u+(uint32_t)(lane&3)*2u;
    const uint32_t sub=within/8u;
    const uint32_t byte=within%8u;
    #pragma unroll
    for(int j=0;j<NT;++j) {
        const uint32_t row=(uint32_t)(wn*(NT*8)+j*8+(lane>>2));
        /* FULL_WARP is instantiated only by the C17 N640=5*N128
         * selector. Every row is valid and every lane must participate.
         * Keep the original bound for all generic/N64 diagnostics. */
        if constexpr(!FULL_WARP)
            if(out_first+row>=output_rows)continue;
        const uint32_t tile=row/32u,local_row=row%32u;
        const uint8_t *base=stage+(size_t)tile*4224u;
        #pragma unroll
        for(uint32_t matrix=0;matrix<2u;++matrix) {
            const uint8_t *payload=base+128u+((group*2u+matrix)*32u+local_row)*8u;
            const uint32_t codes=load_u32(payload),aux=load_u32(payload+4u);
            const uint32_t c0=(codes>>(sub*8u))&255u;
            const uint32_t c1=(codes>>((sub+1u)*8u))&255u;
            const uint64_t v0=__ldg(lie_qwen4exp_iq2xxs_grid+c0);
            const uint64_t v1=__ldg(lie_qwen4exp_iq2xxs_grid+c1);
            const uint32_t sign0=(aux>>(7u*sub))&127u;
            const uint32_t sign1=(aux>>(7u*(sub+1u)))&127u;
            const uint32_t signs0=sign0^((__popc(sign0)&1u)<<7u);
            const uint32_t signs1=sign1^((__popc(sign1)&1u)<<7u);
            const uint16_t half=(uint16_t)base[(matrix*32u+local_row)*2u]|
                (uint16_t)((uint16_t)base[(matrix*32u+local_row)*2u+1u]<<8u);
            const auto coefficient=lie_iq2_coefficients::prepare(half,aux>>28u);
            const uint64_t grids[2]={v0,v1};
            const uint32_t signs[2]={signs0,signs1};
            #pragma unroll
            for(int h=0;h<2;++h) {
                const uint32_t word=lie_iq2_coefficients::pair<FULL_WARP>(coefficient,
                    (uint32_t)(grids[h]>>(byte*8u))&65535u,(signs[h]>>byte)&3u);
                fragments[matrix].b[j][0][h]=word;
            }
        }
    }
}

#endif


#include "qwen4exp_shared_q8_prefill.cuh"
