// SPDX-License-Identifier: MIT AND Apache-2.0
// Original streamed prologue/K loop; no guard, retained for literal stage reuse.
    const uint32_t k_tiles=(physical_k+TILE_K-1u)/TILE_K;
    const uint32_t weight_blocks=physical_k/256u;
#if defined(LIE_IQ2_ROW_WARP_INPUT_ROWS) && LIE_IQ2_ROW_WARP_INPUT_ROWS
#if defined(LIE_IQ2_ROW_LARGE_N64_K64) && LIE_IQ2_ROW_LARGE_N64_K64
    static_assert(BM>=48&&BM<=64&&TILE_K==64&&THREADS==256,
#elif defined(LIE_IQ2_ROW_LARGE_ROW_PARTITION) && LIE_IQ2_ROW_LARGE_ROW_PARTITION
    static_assert((BM==16||BM==32)&&TILE_K==128&&THREADS==256,
#else
    static_assert(BM>=48&&BM<=64&&TILE_K==128&&THREADS==256,
#endif
        "Private warp input rows retain the readonly K128 geometry");
#if defined(LIE_IQ2_ROW_WARP_INPUT_OFFSETS) && LIE_IQ2_ROW_WARP_INPUT_OFFSETS
    const iq2_warp_input_offset_rows<LIE_IQ2_INPUT_PRECOMPUTED> input_rows={input_offset_cache.first,input_offset_cache.second};
#else
    const iq2_warp_input_rows input_rows(route,top_k,(uint32_t)lane);
#endif
#endif
    int next_tile=0,queued=0;
    if constexpr(PIPELINED) {
        for(int s=0;s<X_STAGES-1&&s<(int)k_tiles;++s) {
#if defined(LIE_IQ2_ROW_CACHE_X_ADDRESS) && LIE_IQ2_ROW_CACHE_X_ADDRESS
            if constexpr(BM>=48)
                queue_route_x_cached_address_uncommitted<BM,THREADS,TILE_K>(x,
                    sx+(size_t)(s%X_STAGES)*BM*TILE_K,input_offsets,active,
                    physical_k,(uint32_t)s*TILE_K,tid);
            else
#endif
            LIE_IQ2_QUEUE_ROUTE_X<BM,THREADS,TILE_K>(x,
#if defined(LIE_IQ2_ROW_WARP_INPUT_ROWS) && LIE_IQ2_ROW_WARP_INPUT_ROWS
                sx+(size_t)s*BM*TILE_K,input_rows,active,physical_k,
                input_stride,(uint32_t)s*TILE_K,tid);
#else
                sx+(size_t)s*BM*TILE_K,route,active,physical_k,
                input_stride,top_k,0u,(uint32_t)s*TILE_K,tid);
#endif
            LIE_IQ2_QUEUE_ROW_SLICE(expert_packed,weight_blocks,(uint32_t)s,
                out_first,output_rows,header_ring,payload_ring,tid,iq2_tile_bytes);
            asm volatile("cp.async.commit_group;" ::: "memory");
            ++next_tile;++queued;
        }
    }
    for(uint32_t tile_index=0;tile_index<k_tiles;++tile_index) {
        const uint32_t k0=tile_index*TILE_K;
        const uint32_t stage=PIPELINED?(tile_index%X_STAGES):0u;
        __nv_bfloat16 *x_tile=sx+(size_t)stage*BM*TILE_K;
        if constexpr(PIPELINED) {
            wait_route_x_groups(queued);
            __syncthreads();
        } else {
            for(int at=tid;at<BM*TILE_K;at+=THREADS) {
                const uint32_t r=(uint32_t)at/TILE_K;
                const uint32_t col=k0+(uint32_t)at%TILE_K;
                if(active[r]&&col<physical_k) {
                    const uint32_t token=route[r]/top_k;
                    x_tile[lie_spark_decode::activation_at<true>((int)r,at%TILE_K,TILE_K)]=x[(uint64_t)token*input_stride+col];
                } else x_tile[lie_spark_decode::activation_at<true>((int)r,at%TILE_K,TILE_K)]=__float2bfloat16_rn(0.f);
            }
        }
        if constexpr(PIPELINED) {
            if(next_tile<(int)k_tiles) {
#if defined(LIE_IQ2_ROW_CACHE_X_ADDRESS) && LIE_IQ2_ROW_CACHE_X_ADDRESS
                if constexpr(BM>=48)
                    queue_route_x_cached_address_uncommitted<BM,THREADS,TILE_K>(x,
                        sx+(size_t)(next_tile%X_STAGES)*BM*TILE_K,input_offsets,
                        active,physical_k,(uint32_t)next_tile*TILE_K,tid);
                else
#endif
                LIE_IQ2_QUEUE_ROUTE_X<BM,THREADS,TILE_K>(x,
                    sx+(size_t)(next_tile%X_STAGES)*BM*TILE_K,
#if defined(LIE_IQ2_ROW_WARP_INPUT_ROWS) && LIE_IQ2_ROW_WARP_INPUT_ROWS
                    input_rows,active,physical_k,input_stride,(uint32_t)next_tile*TILE_K,tid);
#else
                    route,active,physical_k,input_stride,top_k,0u,
                    (uint32_t)next_tile*TILE_K,tid);
#endif
                LIE_IQ2_QUEUE_ROW_SLICE(expert_packed,weight_blocks,(uint32_t)next_tile,
                    out_first,output_rows,header_ring,payload_ring,tid,iq2_tile_bytes);
                asm volatile("cp.async.commit_group;" ::: "memory");
                ++next_tile;
                ++queued;
            }
        }
        const uint32_t weight_stage=(tile_index/WEIGHT_SLICES)%W_STAGES;
#if defined(LIE_IQ2_ROW_SMALL_K32_SCALE_CACHE) && LIE_IQ2_ROW_SMALL_K32_SCALE_CACHE
#if defined(LIE_IQ2_ROW_SMALL_WIDE_COLUMNS) && LIE_IQ2_ROW_SMALL_WIDE_COLUMNS
        static_assert((BM==16||BM==32)&&BN==128&&NT==2&&THREADS==256,
            "Private small K32 scales require complete eight-warp N128 rows");
        iq2_small_k32_scale_cache<2> small_k32_scales;
#else
        static_assert(BM>=48||(BN==128&&NT==4&&THREADS==128),
            "Private small K32 scales require complete four-warp N128 rows");
        iq2_small_k32_scale_cache<4> small_k32_scales;
#endif
        if constexpr(BM<=32)
            prepare_iq2_small_k32_scale_cache(small_k32_scales,
                header_ring+(size_t)weight_stage*HEADER_BYTES,
                payload_ring+(size_t)stage*PAYLOAD_BYTES,wn,lane);
#endif
#if defined(LIE_IQ2_ROW_K32_SCALE_CACHE) && LIE_IQ2_ROW_K32_SCALE_CACHE
#if defined(LIE_IQ2_ROW_LARGE_N64_K64) && LIE_IQ2_ROW_LARGE_N64_K64
        static_assert(BM>=48&&BM<=64&&BN==64&&NT==1&&THREADS==256,
            "Private N64 K64 keeps the original K32 scale lifetime");
#else
        static_assert(BM<48||(BM<=64&&BN==128&&NT==2&&THREADS==256),
            "Private K32 FP32 scales require complete N128 large rows");
#endif
#if defined(LIE_IQ2_ROW_REGISTER_COEFFICIENTS) && LIE_IQ2_ROW_REGISTER_COEFFICIENTS
        static_assert(BM>=48&&TILE_K==128,
            "Register coefficients retain the original large K128 parent");
        iq2_register_coefficients<2> register_coefficients;
#else
#if defined(LIE_IQ2_ROW_LARGE_N64_K64) && LIE_IQ2_ROW_LARGE_N64_K64
        iq2_k32_scale_cache<1> k32_scales;
#else
        iq2_k32_scale_cache<2> k32_scales;
#endif
#if defined(LIE_IQ2_ROW_LARGE_ROW_PARTITION) && LIE_IQ2_ROW_LARGE_ROW_PARTITION
        if constexpr(true)
#else
        if constexpr(BM>=48)
#endif
#if (!defined(LIE_IQ2_ROW_LARGE_K64) || !LIE_IQ2_ROW_LARGE_K64) && \
    (!defined(LIE_IQ2_ROW_LARGE_K128) || !LIE_IQ2_ROW_LARGE_K128)
            prepare_iq2_k32_scale_cache(k32_scales,
                header_ring+(size_t)weight_stage*HEADER_BYTES,
                payload_ring+(size_t)stage*PAYLOAD_BYTES,wn,lane);
#else
            (void)k32_scales; // Prepared for each original K32 half below.
#endif
#endif
#endif
#if defined(LIE_IQ2_ROW_INTEGER_COFACTOR) && LIE_IQ2_ROW_INTEGER_COFACTOR
        static_assert(BM<48||(BM<=64&&BN==128&&NT==2&&THREADS==256),
            "Private K32 integer cofactors require complete N128 large rows");
        iq2_integer_cofactor<2> integer_cofactors;
#if !defined(LIE_IQ2_ROW_INTEGER_K128) || !LIE_IQ2_ROW_INTEGER_K128
        if constexpr(BM>=48)
            prepare_iq2_integer_cofactor(integer_cofactors,
                header_ring+(size_t)weight_stage*HEADER_BYTES,
                payload_ring+(size_t)stage*PAYLOAD_BYTES,wn,lane);
#else
        static_assert(BM>=48&&BM<=64&&BN==128&&NT==2&&TILE_K==128,
            "Integer K128 keeps the original large geometry");
#if defined(LIE_IQ2_ROW_K32_SCALE_CACHE) && LIE_IQ2_ROW_K32_SCALE_CACHE
#error "Integer K128 must not select the floating coefficient decoder"
#endif
#endif
#endif
#if defined(LIE_IQ2_ROW_WARP_COEFFICIENTS) && LIE_IQ2_ROW_WARP_COEFFICIENTS
        static_assert(BM<48||(BM<=64&&BN==128&&NT==2&&THREADS==256),
            "Private K32 warp coefficient residency requires complete N128 large rows");
        // The type fixes NT2. Small NT4 bodies keep an unused four-word object
        // so their original decoder and machine code can remain unchanged.
        iq2_warp_coefficients<2> warp_coefficients;
        if constexpr(BM>=48)
            prepare_iq2_warp_coefficients(warp_coefficients,
                header_ring+(size_t)weight_stage*HEADER_BYTES,
                payload_ring+(size_t)stage*PAYLOAD_BYTES,wn,lane);
#endif
#if defined(LIE_IQ2_ROW_SHARED_COEFFICIENTS) && LIE_IQ2_ROW_SHARED_COEFFICIENTS
#if defined(LIE_IQ2_ROW_SKIP_ENQUEUE_BARRIER) && LIE_IQ2_ROW_SKIP_ENQUEUE_BARRIER
#error "Shared coefficients require the original publication barrier"
#endif
        if constexpr(BM>=48)
            prepare_iq2_shared_coefficients(
                header_ring+(size_t)weight_stage*HEADER_BYTES,
                payload_ring+(size_t)stage*PAYLOAD_BYTES,shared_coefficients,
                out_first,output_rows,(unsigned)tid);
#endif
#if !defined(LIE_IQ2_ROW_SKIP_ENQUEUE_BARRIER) || !LIE_IQ2_ROW_SKIP_ENQUEUE_BARRIER
        __syncthreads();
#endif
#if defined(LIE_IQ2_ROW_REGISTER_HEADERS) && LIE_IQ2_ROW_REGISTER_HEADERS
        if((tile_index%WEIGHT_SLICES)==0u)
            load_iq2_cached_headers<NT>(cached_headers,
                header_ring+(size_t)weight_stage*HEADER_BYTES,
                out_first,output_rows,wn,lane);
#endif
#if defined(LIE_IQ2_ROW_K32_PAIR) && LIE_IQ2_ROW_K32_PAIR
        // The original generic fallback locals stay declared for the retained
        // body below; this packed-only branch needs none of those fallbacks.
        (void)ROW_PAIR_RNE;(void)expert_gate;(void)expert_up;
        (void)compressed_gate;(void)compressed_up;
        static_assert((BM==48||BM==64)&&BN==128&&TILE_K==128&&THREADS==256&&NT==2,
            "Paired K16 steps require the original large K128 scale-cache parent");
        // Preserve the ascending K16 sequence and one scale preparation per
        // original K32. Only the two inner offsets become compile-time values;
        // the four K32 groups remain rolled, with no extra stage or barrier.
#if defined(LIE_IQ2_ROW_K32_PAIR_M48_ONLY) && LIE_IQ2_ROW_K32_PAIR_M48_ONLY
        if constexpr(BM==48) {
#else
        if constexpr(true) {
#endif
        #pragma unroll 1
        for(int group=0;group<TILE_K;group+=32) {
            const uint8_t *k32_payload=payload_ring+(size_t)stage*PAYLOAD_BYTES+
                (uint32_t)(group/32)*2048u;
            prepare_iq2_k32_scale_cache(k32_scales,
                header_ring+(size_t)weight_stage*HEADER_BYTES,k32_payload,wn,lane);
            #pragma unroll
            for(int half=0;half<2;++half) {
                const int kb=group+half*16;
                lie_spark_decode::source_fragment<1,NT> fragments[2]={};
                decode_packed_iq2_pair_k32_scale_cache<NT>(fragments,k32_scales,
                    k32_payload,(uint32_t)half*16u,wn,lane);
                #pragma unroll
                for(int mi=0;mi<MT;++mi) {
                    uint32_t a[4];lie_spark_decode::tile16<true,NT>::load_activation_swizzled(
                        a,x_tile+(wm*(BM/WM)+mi*16)*TILE_K,kb,TILE_K);
                    gate_acc[mi].multiply_fragment(a,fragments[0]);
                    up_acc[mi].multiply_fragment(a,fragments[1]);
                }
            }
        }
        } else {
#endif
#if defined(LIE_IQ2_ROW_UNROLL_K16) && LIE_IQ2_ROW_UNROLL_K16
        #pragma unroll
#endif
#if (defined(LIE_IQ2_ROW_LARGE_K64) && LIE_IQ2_ROW_LARGE_K64) || \
    (defined(LIE_IQ2_ROW_LARGE_K128) && LIE_IQ2_ROW_LARGE_K128)
        // Keep one K16 loop and the original per-output MMA sequence. Its K32
        // coefficient lifetime still spans exactly two original K16 uses.
        #pragma unroll 1
#endif
        for(int kb=0;kb<TILE_K;kb+=16) {
#if (defined(LIE_IQ2_ROW_LARGE_K64) && LIE_IQ2_ROW_LARGE_K64) || \
    (defined(LIE_IQ2_ROW_LARGE_K128) && LIE_IQ2_ROW_LARGE_K128)
            const uint8_t *k32_payload=payload_ring+(size_t)stage*PAYLOAD_BYTES+
#if defined(LIE_IQ2_ROW_LARGE_N64_K64) && LIE_IQ2_ROW_LARGE_N64_K64
                (uint32_t)(kb/32)*1024u;
#else
                (uint32_t)(kb/32)*2048u;
#endif
#if defined(LIE_IQ2_ROW_INTEGER_K128) && LIE_IQ2_ROW_INTEGER_K128
            if(!(kb%32))prepare_iq2_integer_cofactor(integer_cofactors,
                header_ring+(size_t)weight_stage*HEADER_BYTES,k32_payload,wn,lane);
#elif defined(LIE_IQ2_ROW_REGISTER_COEFFICIENTS) && LIE_IQ2_ROW_REGISTER_COEFFICIENTS
            if(!(kb%32))prepare_iq2_register_coefficients(register_coefficients,
                header_ring+(size_t)weight_stage*HEADER_BYTES,k32_payload,wn,lane);
#else
            if(!(kb%32))prepare_iq2_k32_scale_cache(k32_scales,
                header_ring+(size_t)weight_stage*HEADER_BYTES,k32_payload,wn,lane);
#endif
#endif
            if constexpr(PACKED) {
#if defined(LIE_IQ2_ROW_WARP_TAIL)
                /* Warp-uniform math guard only. Cooperative copies, waits and
                 * every block barrier stay outside this branch. */
                if(lie_spark_iq2_columns256_warp_active(blockIdx.x,(uint32_t)wn)) {
#endif
                lie_spark_decode::source_fragment<1,NT> fragments[2]={};
#if defined(LIE_IQ2_ROW_SMALL_K32_SCALE_CACHE) && LIE_IQ2_ROW_SMALL_K32_SCALE_CACHE
                if constexpr(BM<=32)
                    decode_packed_iq2_pair_small_k32_scale_cache<NT>(fragments,
                        small_k32_scales,payload_ring+(size_t)stage*PAYLOAD_BYTES,
                        k0%256u+(uint32_t)kb,wn,lane);
                else
#endif
#if defined(LIE_IQ2_ROW_REGISTER_COEFFICIENTS) && LIE_IQ2_ROW_REGISTER_COEFFICIENTS
                if constexpr(BM>=48)
                    decode_packed_iq2_pair_register_coefficients<NT>(fragments,
                        register_coefficients,k32_payload,
                        k0%256u+(uint32_t)kb,wn,lane);
                else
#elif defined(LIE_IQ2_ROW_K32_SCALE_CACHE) && LIE_IQ2_ROW_K32_SCALE_CACHE
#if defined(LIE_IQ2_ROW_LARGE_ROW_PARTITION) && LIE_IQ2_ROW_LARGE_ROW_PARTITION
                if constexpr(true)
#else
                if constexpr(BM>=48)
#endif
                    decode_packed_iq2_pair_k32_scale_cache<NT>(fragments,
#if (defined(LIE_IQ2_ROW_LARGE_K64) && LIE_IQ2_ROW_LARGE_K64) || \
    (defined(LIE_IQ2_ROW_LARGE_K128) && LIE_IQ2_ROW_LARGE_K128)
                        k32_scales,k32_payload,
#else
                        k32_scales,payload_ring+(size_t)stage*PAYLOAD_BYTES,
#endif
                        k0%256u+(uint32_t)kb,wn,lane);
                else
#endif
#if defined(LIE_IQ2_ROW_INTEGER_COFACTOR) && LIE_IQ2_ROW_INTEGER_COFACTOR
                if constexpr(BM>=48)
                    decode_packed_iq2_pair_integer_cofactor<NT>(fragments,
#if defined(LIE_IQ2_ROW_INTEGER_K128) && LIE_IQ2_ROW_INTEGER_K128
                        integer_cofactors,k32_payload,
#else
                        integer_cofactors,payload_ring+(size_t)stage*PAYLOAD_BYTES,
#endif
                        k0%256u+(uint32_t)kb,wn,lane);
                else
#endif
#if defined(LIE_IQ2_ROW_WARP_COEFFICIENTS) && LIE_IQ2_ROW_WARP_COEFFICIENTS
                if constexpr(BM>=48)
                    decode_packed_iq2_pair_warp_coefficients<NT>(fragments,
                        warp_coefficients,payload_ring+(size_t)stage*PAYLOAD_BYTES,
                        k0%256u+(uint32_t)kb,wn,lane);
                else
#endif
#if defined(LIE_IQ2_ROW_SHARED_COEFFICIENTS) && LIE_IQ2_ROW_SHARED_COEFFICIENTS
                if constexpr(BM>=48)
                    decode_packed_iq2_pair_shared_coefficients<NT>(fragments,
                        shared_coefficients,payload_ring+(size_t)stage*PAYLOAD_BYTES,
                        out_first,output_rows,k0%256u+(uint32_t)kb,wn,lane);
                else
#endif
#if defined(LIE_IQ2_ROW_REGISTER_HEADERS) && LIE_IQ2_ROW_REGISTER_HEADERS
                decode_packed_iq2_pair_cached_headers<NT>(fragments,cached_headers,
                    payload_ring+(size_t)stage*PAYLOAD_BYTES,
                    out_first,output_rows,k0%256u+(uint32_t)kb,wn,lane);
#else
                decode_packed_iq2_pair_streamed_k32<NT,
                    ACTIVE_ROWS==16u&&(LIE_SPARK_IQ2_PREFILL_COFACTOR_TABLE&2u)!=0u,ROW_PAIR_RNE>(fragments,
                    header_ring+(size_t)weight_stage*HEADER_BYTES,
                    payload_ring+(size_t)stage*PAYLOAD_BYTES,
                    out_first,output_rows,k0%256u+(uint32_t)kb,wn,lane);
#endif
#if defined(LIE_IQ2_ROW_M8_TRANSPOSE) && LIE_IQ2_ROW_M8_TRANSPOSE
                static_assert(BM==8&&NT==4&&TILE_K==32&&THREADS==128,
                    "Transposed operands require the original small K32 decoder");
                // Original B fragments become A without conversion/shuffles.
                // The original swizzled input rows become the two B registers.
                const unsigned row=(unsigned)lane>>2u;
                const unsigned pair=2u*((unsigned)lane&3u);
                const uint32_t b0=*reinterpret_cast<const uint32_t *>(x_tile+
                    lie_spark_decode::activation_at<true>((int)row,kb+(int)pair,TILE_K));
                const uint32_t b1=*reinterpret_cast<const uint32_t *>(x_tile+
                    lie_spark_decode::activation_at<true>((int)row,kb+(int)pair+8,TILE_K));
                #pragma unroll
                for(int j=0;j<2;++j) {
                    const uint32_t ga[4]={fragments[0].b[2*j][0][0],fragments[0].b[2*j+1][0][0],
                        fragments[0].b[2*j][0][1],fragments[0].b[2*j+1][0][1]};
                    const uint32_t ua[4]={fragments[1].b[2*j][0][0],fragments[1].b[2*j+1][0][0],
                        fragments[1].b[2*j][0][1],fragments[1].b[2*j+1][0][1]};
                    qmm_frag::mma(gate_acc[j],ga,b0,b1);
                    qmm_frag::mma(up_acc[j],ua,b0,b1);
                }
#else
                #pragma unroll
                for(int mi=0;mi<MT;++mi) {
                    uint32_t a[4];lie_spark_decode::tile16<true,NT>::load_activation_swizzled(
                        a,x_tile+(wm*(BM/WM)+mi*16)*TILE_K,kb,TILE_K);
                    gate_acc[mi].multiply_fragment(a,fragments[0]);
                    up_acc[mi].multiply_fragment(a,fragments[1]);
                }
#endif
#if defined(LIE_IQ2_ROW_WARP_TAIL)
                }
#endif
            }
#if !defined(LIE_IQ2_ROW_M8_TRANSPOSE) || !LIE_IQ2_ROW_M8_TRANSPOSE
            else for(uint32_t matrix=0;matrix<2u;++matrix) {
                auto source=[&](int nr,int kc) {
                    const uint32_t row=(uint32_t)(wn*(BN/WN)+nr),col=k0+(uint32_t)kc;
                    if(out_first+row>=output_rows||col>=physical_k)return 0.f;
                    if constexpr(PIPELINED) {
                        const uint8_t *compressed=matrix?compressed_up:compressed_gate;
                        const uint8_t *block=compressed+
                            ((size_t)weight_stage*BN+row)*PREFILL_WEIGHT_STRIDE;
                        return iq2_xxs_value_parts(block,block+block[68],k0%256u+(uint32_t)kc);
                    } else return expert_weight_value((matrix?expert_up:expert_gate)+
                        (uint64_t)(out_first+row)*row_bytes,LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS,col);
                };
                const auto fragment=lie_spark_decode::tile16<true,NT>::template decode_source<1>(source,kb);
                #pragma unroll
                for(int mi=0;mi<MT;++mi) {
                    uint32_t a[4];lie_spark_decode::tile16<true,NT>::load_activation_swizzled(a,x_tile+(wm*(BM/WM)+mi*16)*TILE_K,kb,TILE_K);
                    if(matrix)up_acc[mi].multiply_fragment(a,fragment);
                    else gate_acc[mi].multiply_fragment(a,fragment);
                }
            }
#endif
        }
#if defined(LIE_IQ2_ROW_K32_PAIR) && LIE_IQ2_ROW_K32_PAIR
        }
#endif
        __syncthreads();
        if constexpr(PIPELINED)--queued;
    }
