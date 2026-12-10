// SPDX-License-Identifier: MIT AND Apache-2.0
// Original ordered Q2 prefill body. No include guard: each entry supplies
// its own validated dimensions and compile-time tile geometry.
#if defined(LIE_Q2_FULL128) && LIE_Q2_FULL128
    static_assert(PIPELINED&&PACKED&&!SHARED&&COLUMN_WARPS&&BN==128&&
        (BM==64||BM==128)&&TILE_K==32&&X_STAGES==2&&W_STAGES==2&&
        route_tile==128u&&groups_per_item==1u,
        "Private full128 pairs retain native K32/X2/W2 arithmetic");
#elif defined(LIE_Q2_PREFILL_N256) && LIE_Q2_PREFILL_N256
    static_assert(PIPELINED&&PACKED&&!SHARED&&COLUMN_WARPS&&BN==256&&
        (BM==16||BM==32||BM==48||BM==64)&&TILE_K==32&&
        X_STAGES==2&&W_STAGES==2,
        "Private Q2 N256 retains the original K32/X2/W2 protocol");
#elif defined(LIE_Q2_ACTIVE_ROW_TILES) && LIE_Q2_ACTIVE_ROW_TILES
    static_assert(PIPELINED&&PACKED&&!SHARED&&COLUMN_WARPS&&BN==128&&
        (BM==16||BM==32||BM==48||BM==64)&&TILE_K==32,
        "Private Q2 active-row tiles require the paired K32/X2 envelope");
#else
    static_assert(TILE_K==64||((TILE_K==16||(TILE_K==32&&COLUMN_WARPS))&&
        PIPELINED&&PACKED&&BM==64&&BN==128&&!SHARED),
        "Q2 staging requires the routed packed M64/N128 shape");
    static_assert(!COLUMN_WARPS||(PIPELINED&&PACKED&&BM==64&&BN==128&&!SHARED&&
        (TILE_K==64||TILE_K==32)),
        "Q2 column warps require the packed M64/N128 pipeline");
#endif
#if defined(LIE_SPARK_Q2_PREFILL_COMPACT_TAIL) && LIE_SPARK_Q2_PREFILL_COMPACT_TAIL
#ifdef LIE_Q2_REGISTER_ROUTES_K32
    static_assert(TILE_K==32&&PACKED&&physical_k==768u&&logical_k==640u,
        "K32 compact tail requires the original fixed useful-K envelope");
    constexpr bool COMPACT_WEIGHT_TAIL=true;
#else
    constexpr bool COMPACT_WEIGHT_TAIL=COLUMN_WARPS&&TILE_K==64;
#endif
#else
    constexpr bool COMPACT_WEIGHT_TAIL=false;
#endif
#if defined(LIE_Q2_SINGLE_PUBLISH) && LIE_Q2_SINGLE_PUBLISH
    static_assert(PIPELINED&&PACKED&&!SHARED&&COLUMN_WARPS&&TILE_K==32&&
        X_STAGES==2&&W_STAGES==2&&BN==128&&
        (BM==16||BM==32||BM==48||BM==64)&&
        physical_k==768u&&logical_k==640u&&output_rows==2560u&&
        input_stride==640u&&top_k==11u&&experts==512u&&shared_expert_id==512u&&
        input_per_route==1u&&output_bf16==1u&&route_tile==64u&&groups_per_item==1u&&
        weight_type==LIE_CUDA_QWEN4EXP_EXPERT_Q2_K,
        "Single publication requires the native Q2 K32/X2/W2 prefill envelope");
#endif
    constexpr uint32_t WEIGHT_SLICES=256u/TILE_K;
#if defined(LIE_Q2_PREFILL_N256_W16) && LIE_Q2_PREFILL_N256_W16
    static_assert(PIPELINED&&PACKED&&!SHARED&&COLUMN_WARPS&&BN==256&&TILE_K==32&&
        (BM==16||BM==32||BM==48||BM==64),"Private N256 sixteen-warp envelope");
    constexpr int WM=1,WN=LIE_Q2_N256_W16_WARPS;
#elif defined(LIE_Q2_WIDE_COLUMNS) && LIE_Q2_WIDE_COLUMNS
    static_assert(PIPELINED&&PACKED&&!SHARED&&COLUMN_WARPS&&BN==128&&TILE_K==32&&
        (BM==16||BM==32||BM==48||BM==64),"Private Q2 sixteen-column-warp envelope");
    constexpr int WM=LIE_Q2_WIDE_WM,WN=LIE_Q2_WIDE_WN;
#else
    constexpr int WM=COLUMN_WARPS?LIE_SPARK_Q2_COLUMN_WM:(BM==64&&BN==128?2:1);
    constexpr int WN=COLUMN_WARPS?LIE_SPARK_Q2_COLUMN_WN:4;
#endif
    constexpr int THREADS=WM*WN*32;
    constexpr int MT=BM/WM/16,NT=BN/WN/8;
#if defined(LIE_Q2_QUARTET_VALUES) || defined(LIE_Q2_LANE_PALETTE_VALUES) || defined(LIE_Q2_PAIRED_PALETTE_VALUES)
    static_assert(PACKED&&PIPELINED&&COLUMN_WARPS&&TILE_K==32&&
        physical_k==768u&&logical_k==640u&&output_rows==2560u&&
        BN==128&&WM==1&&WN==8&&NT==2&&output_rows%BN==0,
        "Q2 quartet shuffles require full N2560 column-warp tiles");
#if defined(LIE_Q2_ACTIVE_ROW_TILES) && LIE_Q2_ACTIVE_ROW_TILES
    static_assert(BM==16||BM==32||BM==48||BM==64,
        "Native Q2 quartet row buckets retain complete weight-copy warps");
#else
    static_assert(BM==64,"Legacy Q2 quartet retains its M64 envelope");
#endif
#endif
#if defined(LIE_Q2_FULL_OUTPUT_GRID) && LIE_Q2_FULL_OUTPUT_GRID
#if defined(LIE_Q2_FULL128) && LIE_Q2_FULL128
    static_assert(PACKED&&PIPELINED&&!SHARED&&COLUMN_WARPS&&BN==128&&
        output_rows==2560u&&WM==1&&WN==8&&NT==2&&THREADS==256&&
        (BM==64||BM==128)&&TILE_K==32&&physical_k==768u&&logical_k==640u&&
        output_bf16==1u,"Full128 pairs preserve the exact twenty-column grid");
#elif defined(LIE_Q2_PREFILL_N256) && LIE_Q2_PREFILL_N256
#if defined(LIE_Q2_PREFILL_N256_W16) && LIE_Q2_PREFILL_N256_W16
    static_assert(PACKED&&PIPELINED&&!SHARED&&COLUMN_WARPS&&BN==256&&
        output_rows==2560u&&WM==1&&WN==16&&NT==2&&THREADS==512&&
        (BM==16||BM==32||BM==48||BM==64)&&TILE_K==32&&
        physical_k==768u&&logical_k==640u&&output_bf16==1u,
        "Private N256 W16 requires exact NT2 ownership and ten-column grid");
#else
    static_assert(PACKED&&PIPELINED&&!SHARED&&COLUMN_WARPS&&BN==256&&
        output_rows==2560u&&WM==1&&WN==8&&NT==4&&
        (BM==16||BM==32||BM==48||BM==64)&&TILE_K==32&&
        physical_k==768u&&logical_k==640u&&output_bf16==1u,
        "Private full N256 requires its exact ten-column grid and NT4 ownership");
#endif
#else
    static_assert(PACKED&&PIPELINED&&!SHARED&&COLUMN_WARPS&&
        BN==LIE_Q2_FULL_BN&&output_rows==LIE_Q2_FULL_N&&WM==1&&WN==8&&NT==2&&
        (BM==16||BM==32||BM==48||BM==64)&&TILE_K==32&&
        physical_k==768u&&logical_k==640u&&output_bf16==1u,
        "Full output removes only bounds proved by the fixed twenty-column grid");
#endif
#endif
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,wm=warp/WN,wn=warp%WN;
    if(__ldg(counts+2)) {
        if(tid==0)atomicOr(status,1u);
        return;
    }
#ifdef LIE_Q2_ITEM_INDEX
    static_assert(groups_per_item==1u,"Explicit Q2 item index owns one route item");
    const uint32_t item=LIE_Q2_ITEM_INDEX;
#else
    const uint32_t item=blockIdx.y/groups_per_item;
#endif
    if(item>=(uint32_t)__ldg(counts))return;
#ifdef LIE_Q2_GROUP_OFFSET
    const uint32_t group_offset=LIE_Q2_GROUP_OFFSET;
#elif defined(LIE_Q2_ITEM_INDEX)
    const uint32_t group_offset=0u;
#else
    const uint32_t group_offset=(blockIdx.y%groups_per_item)*BM;
#endif
    const int32_t expert_id=__ldg(items+3u*item);
    const uint32_t first=(uint32_t)__ldg(items+3u*item+1u);
    const uint32_t count=(uint32_t)__ldg(items+3u*item+2u);
    const uint32_t out_first=blockIdx.x*BN;
#ifdef LIE_Q2_REGISTER_ROUTES
#if defined(LIE_Q2_FULL128) && LIE_Q2_FULL128
    static_assert(PIPELINED&&PACKED&&!SHARED&&COLUMN_WARPS&&BN==128&&
        (BM==64||BM==128),"Full128 pairs require a typed register route view");
#elif defined(LIE_Q2_PREFILL_N256) && LIE_Q2_PREFILL_N256
    static_assert(PIPELINED&&PACKED&&!SHARED&&COLUMN_WARPS&&BN==256&&
        (BM==16||BM==32||BM==48||BM==64),
        "Private N256 retains the same full-warp route protocol");
#elif defined(LIE_Q2_ACTIVE_ROW_TILES) && LIE_Q2_ACTIVE_ROW_TILES
    static_assert(PIPELINED&&PACKED&&!SHARED&&COLUMN_WARPS&&BN==128&&
        (BM==16||BM==32||BM==48||BM==64),
        "Private row tiles retain the original full-warp route protocol");
#else
    static_assert(PIPELINED&&PACKED&&!SHARED&&COLUMN_WARPS&&BM==64&&BN==128,
        "Register-route protocol is qualified only for routed column prefill");
#endif
    const lie_spark_q2_route_window window={group_offset,count,route_tile};
    const q2_active_route_view active={window};
#if defined(LIE_Q2_FULL128) && LIE_Q2_FULL128
    const typename q2_pair128_route_type<BM>::type route(members,first,window);
#else
    const q2_warp_route_registers route(members,first,window);
#endif
#else
    __shared__ uint32_t route[BM],active[BM];
    for(uint32_t r=(uint32_t)tid;r<BM;r+=THREADS) {
        const uint32_t offset=group_offset+r;
        active[r]=offset<count&&offset<route_tile;
        route[r]=0u;
        if(active[r])route[r]=(uint32_t)__ldg(members+first+offset);
    }
#endif
    __syncthreads();
    const uint32_t available=count>group_offset?count-group_offset:0u;
#if defined(LIE_Q2_FULL128) && LIE_Q2_FULL128
    const uint32_t active_rows=available<(uint32_t)BM?available:(uint32_t)BM;
#else
    const uint32_t active_rows=available<route_tile-group_offset?available:route_tile-group_offset;
#endif
    if(shared_expert_id&&expert_id==(int32_t)shared_expert_id) {
#ifndef LIE_Q2_REGISTER_ROUTES
        if constexpr(SHARED) {
            extern __shared__ __align__(32) unsigned char shared_q8_bytes[];
            shared_q8_prefill<PIPELINED,BM,BN,false>(x,shared_w0,shared_w1,output,
                route,active,active_rows,logical_k,input_stride,top_k,input_per_route,
                output_rows,out_first,output_bf16,0.f,shared_q8_bytes);
            return;
        }
        else {
#else
        {
#endif
#ifdef LIE_Q2_PAIR_OUTPUT_STORES
            static_assert(output_bf16==1u&&output_rows%2u==0u&&BN%2==0,
                "Paired Q2 stores require full even BF16 rows");
            for(int at=tid;at<BM*BN/2;at+=THREADS) {
                const uint32_t r=(uint32_t)at/(BN/2);
                const uint32_t col=out_first+2u*((uint32_t)at%(BN/2));
                const size_t index=(size_t)route[r]*output_rows+col;
                #if defined(LIE_Q2_FULL_OUTPUT_GRID) && LIE_Q2_FULL_OUTPUT_GRID
                if(active[r])
#else
                if(active[r]&&col+1u<output_rows)
#endif
                    static_cast<uint32_t *>(output)[index/2u]=0u;
            }
#else
            for(int at=tid;at<BM*BN;at+=THREADS) {
                const uint32_t r=(uint32_t)at/BN;
                const uint32_t col=out_first+(uint32_t)at%BN;
#ifdef LIE_Q2_REGISTER_ROUTES
                const size_t index=(size_t)route[r]*output_rows+col;
#endif
                if(active[r]&&col<output_rows) {
#ifndef LIE_Q2_REGISTER_ROUTES
                    const size_t index=(size_t)route[r]*output_rows+col;
#endif
                    if(output_bf16)static_cast<__nv_bfloat16*>(output)[index]=__float2bfloat16_rn(0.f);
                    else static_cast<float*>(output)[index]=0.f;
                }
            }
#endif
            return;
        }
    }
    if(expert_id<0||(uint32_t)expert_id>=experts) {
        if(tid==0)atomicOr(status,1u);
        return;
    }

    const uint64_t row_bytes=(uint64_t)(physical_k/256u)*
        (weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS?66u:84u);
    const uint8_t *expert_weights=PACKED?nullptr:weights+(uint64_t)(uint32_t)expert_id*output_rows*row_bytes;
    const uint8_t *expert_packed=PACKED?
        packed_weights+(uint64_t)(uint32_t)expert_id*(output_rows/32u)*
            (physical_k/256u)*2688u:nullptr;
    extern __shared__ __align__(32) unsigned char shared_bytes[];
    __nv_bfloat16 *sx=reinterpret_cast<__nv_bfloat16*>(shared_bytes);
    constexpr int x_stages=PIPELINED?X_STAGES:1;
    uint8_t *compressed=reinterpret_cast<uint8_t*>(sx+x_stages*BM*TILE_K);
    lie_spark_decode::tile16<true,NT> acc[MT];
    for(int mi=0;mi<MT;++mi)acc[mi].clear();

    const uint32_t k_tiles=((PACKED?logical_k:physical_k)+TILE_K-1u)/TILE_K;
    const uint32_t weight_blocks=physical_k/256u;
#if defined(LIE_Q2_BULK_WEIGHT) && LIE_Q2_BULK_WEIGHT
    static_assert(PIPELINED&&PACKED&&!SHARED&&COLUMN_WARPS&&
        BN==128&&TILE_K==32&&X_STAGES==2&&W_STAGES==2&&
        physical_k==768u&&logical_k==640u&&output_rows==2560u,
        "Bulk Q2 weights retain the original full-column X2/W2 envelope");
    lie_q2_bulk::init(weight_barrier,tid);
#endif
#if defined(LIE_Q2_CACHE_COPY_POINTER) && LIE_Q2_CACHE_COPY_POINTER
    static_assert(PIPELINED&&PACKED&&!SHARED&&COLUMN_WARPS&&THREADS==256&&
        TILE_K==32&&logical_k==640u&&input_stride==640u&&input_per_route==1u,
        "Cached copies require the complete fixed K32 native input envelope");
    const q2_thread_copy_pointer<BM> copy_pointer(x,route,active);
#endif
#ifdef LIE_Q2_CACHE_K256_HEADERS
    static_assert(PACKED&&PIPELINED&&COLUMN_WARPS&&TILE_K==32&&
        physical_k==768u&&logical_k==640u&&output_rows==2560u,
        "Cached Q2 headers require the qualified fixed K32 shape");
    float cached_scale[NT]={},cached_minimum[NT]={};
#endif
    int next_tile=0,queued=0;
    if constexpr(PIPELINED) {
        /* Source Pre stages STAGES-1 groups before the first MMA. Keep one
         * activation tile per async group; packed K256 operands have their
         * own ring because four K64 tiles reuse each source block. */
        for(int s=0;s<X_STAGES-1&&s<(int)k_tiles;++s) {
#if defined(LIE_Q2_CACHE_COPY_POINTER) && LIE_Q2_CACHE_COPY_POINTER
            queue_q2_cached_copy_uncommitted(copy_pointer,
                sx+(size_t)s*BM*TILE_K,(uint32_t)s*TILE_K);
#else
            queue_route_x_tile_uncommitted<BM,THREADS,TILE_K>(x,
                sx+(size_t)s*BM*TILE_K,route,active,logical_k,
                input_stride,top_k,input_per_route,(uint32_t)s*TILE_K,tid);
#endif
            if(s==0) {
#if defined(LIE_Q2_BULK_WEIGHT) && LIE_Q2_BULK_WEIGHT
                lie_q2_bulk::issue(expert_packed,weight_blocks,0u,out_first,
                    compressed,weight_barrier,tid);
#else
                if constexpr(PACKED)
                    queue_packed_q2_down_block_uncommitted<BN,THREADS,COMPACT_WEIGHT_TAIL>(expert_packed,
                        weight_blocks,0u,out_first,output_rows,compressed,0u,tid);
                else queue_expert_block_tile_uncommitted<BN,THREADS>(expert_weights,row_bytes,weight_type,
                    out_first,output_rows,0u,compressed,0u,tid);
#endif
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            ++next_tile;++queued;
        }
    }
#ifdef LIE_Q2_KEEP_OUTER_LOOP_ROLLED
    #pragma unroll 1
#endif
    for(uint32_t tile_index=0;tile_index<k_tiles;++tile_index) {
        const uint32_t k0=tile_index*TILE_K;
        const uint32_t stage=PIPELINED?(tile_index%X_STAGES):0u;
        __nv_bfloat16 *x_tile=sx+(size_t)stage*BM*TILE_K;
        if constexpr(PIPELINED) {
            wait_route_x_groups(queued);
#if defined(LIE_Q2_BULK_WEIGHT) && LIE_Q2_BULK_WEIGHT
            // The activation group no longer waits for a future K256 weight
            // block. Acquire that independent transaction only on first use.
            if(tile_index%WEIGHT_SLICES==0u)
                lie_q2_bulk::wait(weight_barrier,tile_index/WEIGHT_SLICES);
#endif
            __syncthreads();
        } else {
            for(int at=tid;at<BM*TILE_K;at+=THREADS) {
                const uint32_t r=(uint32_t)at/TILE_K;
                const uint32_t col=k0+(uint32_t)at%TILE_K;
                if(active[r]&&col<logical_k) {
                    const uint32_t input_row=input_per_route?route[r]:route[r]/top_k;
                    x_tile[lie_spark_decode::activation_at<true>((int)r,at%TILE_K,TILE_K)]=x[(uint64_t)input_row*input_stride+col];
                } else x_tile[lie_spark_decode::activation_at<true>((int)r,at%TILE_K,TILE_K)]=__float2bfloat16_rn(0.f);
            }
        }
        const uint32_t weight_stage=(tile_index/WEIGHT_SLICES)%W_STAGES;
#ifdef LIE_Q2_CACHE_K256_HEADERS
        /* The producer group has completed and the CTA barrier above makes
         * this K256 block visible. Its headers remain live until the next
         * block; prefetch still uses the other slot in the weight ring. */
        if(tile_index%WEIGHT_SLICES==0u)
            load_packed_q2_headers<NT>(cached_scale,cached_minimum,
                compressed+(size_t)weight_stage*(BN/32u)*2688u,
                out_first,output_rows,wn,lane);
#endif
        if constexpr(PIPELINED) {
            if(next_tile<(int)k_tiles) {
#if defined(LIE_Q2_CACHE_COPY_POINTER) && LIE_Q2_CACHE_COPY_POINTER
                queue_q2_cached_copy_uncommitted(copy_pointer,
                    sx+(size_t)(next_tile%X_STAGES)*BM*TILE_K,(uint32_t)next_tile*TILE_K);
#else
                queue_route_x_tile_uncommitted<BM,THREADS,TILE_K>(x,
                    sx+(size_t)(next_tile%X_STAGES)*BM*TILE_K,
                    route,active,logical_k,input_stride,top_k,input_per_route,
                    (uint32_t)next_tile*TILE_K,tid);
#endif
                const uint32_t next_weight=tile_index==1u?2u:tile_index/WEIGHT_SLICES+
                    (W_STAGES>2&&tile_index>=WEIGHT_SLICES?2u:1u);
                const bool weight_prefetch=(tile_index%WEIGHT_SLICES==0u||
                    (W_STAGES>2&&tile_index==1u))&&next_weight<weight_blocks;
                if(weight_prefetch) {
                    const uint32_t block=next_weight;
#if defined(LIE_Q2_BULK_WEIGHT) && LIE_Q2_BULK_WEIGHT
                    lie_q2_bulk::issue(expert_packed,weight_blocks,block,out_first,
                        compressed,weight_barrier,tid);
#else
                    if constexpr(PACKED)
                        queue_packed_q2_down_block_uncommitted<BN,THREADS,COMPACT_WEIGHT_TAIL>(expert_packed,
                            weight_blocks,block,out_first,output_rows,
                            compressed,block%W_STAGES,tid);
                    else queue_expert_block_tile_uncommitted<BN,THREADS>(expert_weights,row_bytes,
                            weight_type,out_first,output_rows,block,
                            compressed,block%W_STAGES,tid);
#endif
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
                ++next_tile;
                ++queued;
            }
        }
#if !defined(LIE_Q2_SINGLE_PUBLISH) || !LIE_Q2_SINGLE_PUBLISH
        __syncthreads();
#endif
        /* In the native X2/W2 trial, these committed copies target the next
         * X bank and a different K256 bank. Current MMA reads neither. The
         * next wait + CTA publication makes the new operands visible. */
        for(int kb=0;kb<TILE_K;kb+=16) {
            auto source=[&](int nr,int kc) {
                const uint32_t row=(uint32_t)(wn*(BN/WN)+nr),col=k0+(uint32_t)kc;
                if(out_first+row>=output_rows||col>=(PACKED?logical_k:physical_k))return 0.f;
                if constexpr(PIPELINED) {
                    const uint8_t *block=compressed+
                        ((size_t)weight_stage*BN+row)*PREFILL_WEIGHT_STRIDE;
                    const uint32_t local=k0%256u+(uint32_t)kc;
                    if(weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS)
                        return iq2_xxs_value_parts(block,block+block[68],local);
                    return q2_k_value(block,local);
                } else return expert_weight_value(expert_weights+
                    (uint64_t)(out_first+row)*row_bytes,weight_type,col);
            };
            lie_spark_decode::source_fragment<1,NT> fragment={};
            if constexpr(PACKED)
#ifdef LIE_Q2_FP32_PAIR_VALUES
                fragment=decode_packed_q2_fp32_pair<NT>(compressed+
                    (size_t)weight_stage*(BN/32u)*2688u,
                    out_first,output_rows,k0%256u+(uint32_t)kb,wn,lane);
#elif defined(LIE_Q2_PAIRED_PALETTE_VALUES)
                fragment=decode_packed_q2_paired_palette<NT>(compressed+
                    (size_t)weight_stage*(BN/32u)*2688u,
                    k0%256u+(uint32_t)kb,wn,lane);
#elif defined(LIE_Q2_LANE_PALETTE_VALUES)
#if defined(LIE_Q2_LANE_PALETTE_LARGE_ROWS) && LIE_Q2_LANE_PALETTE_LARGE_ROWS
                if constexpr(BM>=48)
#endif
                fragment=decode_packed_q2_lane_palette<NT>(compressed+
                    (size_t)weight_stage*(BN/32u)*2688u,
                    k0%256u+(uint32_t)kb,wn,lane);
#if defined(LIE_Q2_LANE_PALETTE_LARGE_ROWS) && LIE_Q2_LANE_PALETTE_LARGE_ROWS
                else fragment=decode_packed_q2_down<NT>(compressed+
                    (size_t)weight_stage*(BN/32u)*2688u,
                    out_first,output_rows,k0%256u+(uint32_t)kb,wn,lane);
#endif
#elif defined(LIE_Q2_QUARTET_VALUES)
                fragment=decode_packed_q2_quartet<NT>(compressed+
                    (size_t)weight_stage*(BN/32u)*2688u,
                    k0%256u+(uint32_t)kb,wn,lane);
#elif defined(LIE_Q2_CACHE_K256_HEADERS)
                fragment=decode_packed_q2_cached_headers<NT>(compressed+
                    (size_t)weight_stage*(BN/32u)*2688u,
                    out_first,output_rows,k0%256u+(uint32_t)kb,wn,lane,
                    cached_scale,cached_minimum);
#else
#if defined(LIE_Q2_FRAGMENT_ROWS48) && LIE_Q2_FRAGMENT_ROWS48
                if constexpr(!lie_spark_q2_fragment_rows48_paired((uint32_t)BM))
                    fragment=decode_packed_q2_down_scalar_rows64<NT>(compressed+
                        (size_t)weight_stage*(BN/32u)*2688u,
                        out_first,output_rows,k0%256u+(uint32_t)kb,wn,lane);
                else
#endif
                fragment=decode_packed_q2_down<NT>(compressed+
                    (size_t)weight_stage*(BN/32u)*2688u,
                    out_first,output_rows,k0%256u+(uint32_t)kb,wn,lane);
#endif
            else fragment=lie_spark_decode::tile16<true,NT>::template decode_source<1>(source,kb);
#if defined(LIE_Q2_COMPLETE_M_TILES) && LIE_Q2_COMPLETE_M_TILES
            /* The native row dispatch has already selected ceil(active/16).
             * Every allocated M16 accumulator is useful, except empty items.
             * Keep that empty case and every individual output-row guard. */
            static_assert(WM==1&&groups_per_item==1u&&route_tile==64u&&
                (BM==16||BM==32||BM==48||BM==64),"Complete native M tiles only");
            if(active_rows) {
            #pragma unroll
            for(int mi=0;mi<MT;++mi) {
#else
            #pragma unroll
            for(int mi=0;mi<MT;++mi)if((uint32_t)(wm*(BM/WM)+mi*16)<active_rows) {
#endif
                uint32_t a[4];lie_spark_decode::tile16<true,NT>::load_activation_swizzled(a,x_tile+(wm*(BM/WM)+mi*16)*TILE_K,kb,TILE_K);
                acc[mi].multiply_fragment(a,fragment);
            }
#if defined(LIE_Q2_COMPLETE_M_TILES) && LIE_Q2_COMPLETE_M_TILES
            }
#endif
        }
#if !defined(LIE_Q2_SINGLE_PUBLISH) || !LIE_Q2_SINGLE_PUBLISH
        __syncthreads();
#endif
        /* Next iteration's publication also retires every warp's current
         * reads before prefetch can overwrite its X bank. K256 bank reuse
         * happens only at tile8 after tile7 readers cross that publication.
         * The final epilogue consumes registers and never reuses staging. */
        if constexpr(PIPELINED)--queued;
    }
#if defined(LIE_Q2_BULK_WEIGHT) && LIE_Q2_BULK_WEIGHT
    // Every issued block has been acquired and the final CTA reader barrier
    // above has retired its consumers. No transaction outlives its object.
    lie_q2_bulk::retire(weight_barrier,tid);
#endif
#if defined(LIE_Q2_COMPLETE_M_TILES) && LIE_Q2_COMPLETE_M_TILES
    /* active[r] below retains the exact per-row tail and empty-item stores. */
    for(int mi=0;mi<MT;++mi)
#else
    for(int mi=0;mi<MT;++mi)if((uint32_t)(wm*(BM/WM)+mi*16)<active_rows)
#endif
        #pragma unroll
        for(int j=0;j<NT;++j)
            #pragma unroll
            for(int h=0;h<2;++h) {
                const uint32_t r=(uint32_t)(wm*(BM/WM)+mi*16+(lane>>2)+h*8);
                const uint32_t col=out_first+(uint32_t)(wn*(BN/WN)+j*8+(lane&3)*2);
#ifdef LIE_Q2_REGISTER_ROUTES
                const size_t route_base=(size_t)route[r]*output_rows;
#endif
#ifdef LIE_Q2_PAIR_OUTPUT_STORES
                /* Output columns are adjacent and even. The entry validates
                 * four-byte alignment; conversion keeps independent RN-even
                 * rounding and the original low/high element order. */
                #if defined(LIE_Q2_FULL_OUTPUT_GRID) && LIE_Q2_FULL_OUTPUT_GRID
                if(active[r])
#else
                if(active[r]&&col+1u<output_rows)
#endif
                {
                    const uint32_t pair=lie_iq2_pair_rne::pack(
                        acc[mi].acc[j][2*h],acc[mi].acc[j][2*h+1]);
                    static_cast<uint32_t *>(output)[(route_base+col)/2u]=pair;
                }
#else
                #pragma unroll
                for(int v=0;v<2;++v)if(active[r]&&col+(uint32_t)v<output_rows) {
#ifdef LIE_Q2_REGISTER_ROUTES
                    const size_t index=route_base+col+v;
#else
                    const size_t index=(size_t)route[r]*output_rows+col+v;
#endif
                    const float value=acc[mi].acc[j][2*h+v];
                    if(output_bf16)static_cast<__nv_bfloat16*>(output)[index]=__float2bfloat16_rn(value);
                    else static_cast<float*>(output)[index]=value;
                }
#endif
            }
