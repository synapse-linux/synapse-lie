// SPDX-License-Identifier: MIT AND Apache-2.0
// Statement body shared by the original global row consumers and the optional
// fused large-item entry. Keep reconstruction, K/MMA/FMA and epilogue order.
    constexpr bool PIPELINED=true,PACKED=true,SHARED=false;
#if defined(LIE_IQ2_ROW_LARGE_N64_K64) && LIE_IQ2_ROW_LARGE_N64_K64
    constexpr int BM=ACTIVE_ROWS,BN=64,X_STAGES=3,W_STAGES=2,TILE_K=64;
    constexpr uint32_t HEADER_BYTES=256u,PAYLOAD_BYTES=2048u;
    static_assert(BM==48||BM==64,"Private N64 K64 geometry covers large rows only");
#define LIE_IQ2_QUEUE_ROW_SLICE queue_iq2_streamed_n64_k64_slice
#elif defined(LIE_IQ2_ROW_LARGE_ROW_PARTITION) && LIE_IQ2_ROW_LARGE_ROW_PARTITION
    constexpr int BM=ACTIVE_ROWS,BN=128,X_STAGES=2,W_STAGES=2,TILE_K=128;
    constexpr uint32_t HEADER_BYTES=512u,PAYLOAD_BYTES=8192u;
    static_assert(BM==16||BM==32,"Private large-row partition covers M16/M32 subtiles");
#define LIE_IQ2_QUEUE_ROW_SLICE queue_iq2_streamed_k128_slice
#elif defined(LIE_IQ2_ROW_M48_K128) && LIE_IQ2_ROW_M48_K128
    constexpr int BM=ACTIVE_ROWS,BN=128,W_STAGES=2;
    constexpr int X_STAGES=BM==48?2:3,TILE_K=BM==48?128:64;
    constexpr uint32_t HEADER_BYTES=512u,PAYLOAD_BYTES=BM==48?8192u:4096u;
    static_assert(BM==48||BM==64,"Private mixed staging covers large rows only");
#define LIE_IQ2_QUEUE_ROW_SLICE queue_iq2_m48_k128_slice<BM>
#elif defined(LIE_IQ2_ROW_LARGE_K128) && LIE_IQ2_ROW_LARGE_K128
    constexpr int BM=ACTIVE_ROWS,BN=128,X_STAGES=2,W_STAGES=2,TILE_K=128;
    constexpr uint32_t HEADER_BYTES=512u,PAYLOAD_BYTES=8192u;
    static_assert(BM==48||BM==64,"Private K128 staging covers large rows only");
#define LIE_IQ2_QUEUE_ROW_SLICE queue_iq2_streamed_k128_slice
#elif defined(LIE_IQ2_ROW_LARGE_K64) && LIE_IQ2_ROW_LARGE_K64
    constexpr int BM=ACTIVE_ROWS,BN=128,X_STAGES=3,W_STAGES=2,TILE_K=64;
    constexpr uint32_t HEADER_BYTES=512u,PAYLOAD_BYTES=4096u;
    static_assert(BM==48||BM==64,"Private K64 staging covers large rows only");
#define LIE_IQ2_QUEUE_ROW_SLICE queue_iq2_streamed_k64_slice
#elif defined(LIE_IQ2_ROW_NIBBLE_PAYLOAD) && LIE_IQ2_ROW_NIBBLE_PAYLOAD
    constexpr int BM=ACTIVE_ROWS,BN=128,X_STAGES=3,W_STAGES=2,TILE_K=32;
    constexpr uint32_t HEADER_BYTES=512u,PAYLOAD_BYTES=4096u;
#define LIE_IQ2_QUEUE_ROW_SLICE(...) queue_iq2_nibble_slice(expert_nibbles,__VA_ARGS__)
#elif defined(LIE_IQ2_ROW_PAIR128_N64) && LIE_IQ2_ROW_PAIR128_N64
    constexpr int BM=ACTIVE_ROWS,BN=64,X_STAGES=3,W_STAGES=2,TILE_K=32;
    constexpr uint32_t HEADER_BYTES=256u,PAYLOAD_BYTES=1024u;
#define LIE_IQ2_QUEUE_ROW_SLICE queue_iq2_pair128_n64_slice
#elif defined(LIE_IQ2_ROW_COLUMNS256)
    constexpr int BM=ACTIVE_ROWS,BN=256,X_STAGES=3,W_STAGES=2,TILE_K=32;
    constexpr uint32_t HEADER_BYTES=1024u,PAYLOAD_BYTES=4096u;
#define LIE_IQ2_QUEUE_ROW_SLICE queue_iq2_streamed_columns256_slice
#else
    constexpr int BM=ACTIVE_ROWS,BN=128,X_STAGES=3,W_STAGES=2,TILE_K=32;
    constexpr uint32_t HEADER_BYTES=512u,PAYLOAD_BYTES=2048u;
#if defined(LIE_IQ2_ROW_SMALL_FULL_OUTPUT) && LIE_IQ2_ROW_SMALL_FULL_OUTPUT
#define LIE_IQ2_QUEUE_ROW_SLICE queue_iq2_streamed_slice<true>
#else
#define LIE_IQ2_QUEUE_ROW_SLICE queue_iq2_streamed_slice
#endif
#endif
#ifdef LIE_IQ2_ROW_PAIR_RNE
    constexpr bool ROW_PAIR_RNE=LIE_IQ2_ROW_PAIR_RNE;
#else
    constexpr bool ROW_PAIR_RNE=false;
#endif
    (void)groups_per_item;
#if defined(LIE_SPARK_IQ2_PREFILL_FIXED_SHAPE) && LIE_SPARK_IQ2_PREFILL_FIXED_SHAPE
    /* The C17 gate/up contract rejects every other geometry before enqueue.
     * Specialize addressing only for the measured packed routed N64 body;
     * raw/short/shared prefill, Q2 down and decode keep their own arithmetic.
     * Routes, input stride, scales and SwiGLU limit remain runtime values. */
    constexpr bool fixed=PIPELINED&&PACKED&&BM==64&&BN==64&&!SHARED;
#else
    constexpr bool fixed=false;
#endif
    const uint32_t output_rows=fixed?640u:output_rows_arg;
    const uint32_t physical_k=fixed?2560u:physical_k_arg;
    const uint32_t top_k=fixed?11u:top_k_arg;
    const uint32_t experts=fixed?512u:experts_arg;
    const uint32_t shared_expert_id=fixed?512u:shared_expert_id_arg;
#if defined(LIE_IQ2_ROW_LARGE_N64_K64) && LIE_IQ2_ROW_LARGE_N64_K64
    constexpr bool COLUMN_WARPS=true;
#elif defined(LIE_IQ2_ROW_LARGE_ROW_PARTITION) && LIE_IQ2_ROW_LARGE_ROW_PARTITION
    constexpr bool COLUMN_WARPS=true;
#elif defined(LIE_IQ2_ROW_SMALL_WIDE_COLUMNS) && LIE_IQ2_ROW_SMALL_WIDE_COLUMNS
    static_assert((BM==16||BM==32)&&BN==128&&TILE_K==32,
        "Private small-row column geometry");
    constexpr bool COLUMN_WARPS=true;
#elif defined(LIE_SPARK_IQ2_PREFILL_COLUMN_WARPS) && LIE_SPARK_IQ2_PREFILL_COLUMN_WARPS
#ifdef LIE_IQ2_ROW_WIDE_M48
    constexpr bool wide_m48=LIE_IQ2_ROW_WIDE_M48;
#else
    constexpr bool wide_m48=false;
#endif
    constexpr bool COLUMN_WARPS=PIPELINED&&PACKED&&!SHARED&&
#if defined(LIE_IQ2_ROW_M48_K128) && LIE_IQ2_ROW_M48_K128
        (BM==64||(wide_m48&&BM==48))&&BN==128&&(TILE_K==64||TILE_K==128);
#elif defined(LIE_IQ2_ROW_LARGE_K128) && LIE_IQ2_ROW_LARGE_K128
        (BM==64||(wide_m48&&BM==48))&&BN==128&&TILE_K==128;
#elif defined(LIE_IQ2_ROW_LARGE_K64) && LIE_IQ2_ROW_LARGE_K64
        (BM==64||(wide_m48&&BM==48))&&BN==128&&(TILE_K==32||TILE_K==64);
#else
        (BM==64||(wide_m48&&BM==48))&&BN==128&&TILE_K==32;
#endif
#else
    constexpr bool COLUMN_WARPS=false;
#endif
#if defined(LIE_IQ2_ROW_LARGE_N64_K64) && LIE_IQ2_ROW_LARGE_N64_K64
    static_assert((BM==48||BM==64)&&BN==64&&TILE_K==64&&COLUMN_WARPS,
        "Private N64 K64 uses eight column warps and one output fragment");
    constexpr uint32_t WEIGHT_SLICES=4u;
    constexpr int WM=1,WN=8,THREADS=256;
#elif defined(LIE_IQ2_ROW_PAIR128) && LIE_IQ2_ROW_PAIR128
    static_assert(ACTIVE_ROWS==128u,"Pair consumer owns two complete64-row items");
    constexpr uint32_t WEIGHT_SLICES=256u/TILE_K;
#if defined(LIE_IQ2_ROW_PAIR128_N64) && LIE_IQ2_ROW_PAIR128_N64
    constexpr int WM=2,WN=4,THREADS=256;
#elif defined(LIE_IQ2_ROW_PAIR128_WM4) && LIE_IQ2_ROW_PAIR128_WM4
    constexpr int WM=4,WN=4,THREADS=512;
#else
    constexpr int WM=2,WN=8,THREADS=512;
#endif
#elif defined(LIE_IQ2_ROW_M8_TRANSPOSE) && LIE_IQ2_ROW_M8_TRANSPOSE
    static_assert(ACTIVE_ROWS==8u,"Private transposed eight-row consumer");
    constexpr uint32_t WEIGHT_SLICES=256u/TILE_K;
    constexpr int WM=1,WN=4,THREADS=128;
#else
    static_assert(ACTIVE_ROWS==16u||ACTIVE_ROWS==32u||ACTIVE_ROWS==48u||ACTIVE_ROWS==64u,
        "Streamed IQ2 row consumers require16/32/48/64 active-row capacity");
    constexpr uint32_t WEIGHT_SLICES=256u/TILE_K;
    constexpr int WM=BN==256?1:(COLUMN_WARPS?LIE_SPARK_IQ2_COLUMN_WM:(BM==64&&BN==128?2:1));
    constexpr int WN=BN==256?16:(COLUMN_WARPS?LIE_SPARK_IQ2_COLUMN_WN:4),THREADS=WM*WN*32;
#endif
    constexpr int MT=BM/WM/16,NT=BN/WN/8;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,wm=warp/WN,wn=warp%WN;
#if defined(LIE_IQ2_ROW_EXPLICIT_CAPACITY)
    if(__ldg(counts+2)||(uint32_t)__ldg(counts)>LIE_IQ2_ROW_EXPLICIT_CAPACITY) {
#elif defined(LIE_IQ2_ROW_PAIR128_COMPACT_HEADS) && LIE_IQ2_ROW_PAIR128_COMPACT_HEADS
    if(__ldg(counts+2)||(uint32_t)__ldg(counts)>a.item_capacity) {
#else
    if(__ldg(counts+2)||(uint32_t)__ldg(counts)>gridDim.y) {
#endif
        if(tid==0)atomicOr(status,1u);
        return;
    }
#if defined(LIE_IQ2_ROW_PAIR128_COMPACT_HEADS) && LIE_IQ2_ROW_PAIR128_COMPACT_HEADS
    const uint32_t pair_count=__ldg(a.pair_heads);
    if(pair_count>LIE_IQ2_PAIR128_MAX_HEADS) {
        if(!tid)atomicOr(status,1u);
        return;
    }
    if(blockIdx.y>=pair_count)return;
    const uint32_t item=__ldg(a.pair_heads+1u+blockIdx.y);
    if(item>=(uint32_t)__ldg(counts)) {
        if(!tid)atomicOr(status,1u);
        return;
    }
#elif defined(LIE_IQ2_ROW_EXPLICIT_ITEM)
    const uint32_t item=LIE_IQ2_ROW_EXPLICIT_ITEM;
#else
    const uint32_t item=blockIdx.y;
#endif
    if(item>=(uint32_t)__ldg(counts))return;
#if defined(LIE_IQ2_ROW_LARGE_ROW_PARTITION) && LIE_IQ2_ROW_LARGE_ROW_PARTITION
    const uint32_t group_offset=blockIdx.z*32u;
#else
    const uint32_t group_offset=0u;
#endif
#if defined(LIE_IQ2_ROW_PAIR128) && LIE_IQ2_ROW_PAIR128
#if defined(LIE_IQ2_ROW_PAIR128_EARLY_REJECT) && LIE_IQ2_ROW_PAIR128_EARLY_REJECT
    // Every lane reads the same immutable item. Reject only valid non-full or
    // shared items before the512-thread rendezvous; invalid metadata still
    // sets the sticky fault. Full routed items retain the original lookup.
    const int full_eligibility=lie_spark_iq2_pair128_full_eligibility(
        __ldg(items+3u*item),__ldg(items+3u*item+1u),__ldg(items+3u*item+2u));
    if(full_eligibility<0) {
        if(tid==0)atomicOr(status,1u);
        return;
    }
    if(!full_eligibility)return;
#endif
    __shared__ lie_spark_iq2_pair128_item selected_pair;
    if(!tid)selected_pair=lie_spark_iq2_pair128_lookup(items,
        (uint32_t)__ldg(counts),item);
    __syncthreads();
    if(selected_pair.role==LIE_IQ2_PAIR_INVALID) {
        if(!tid)atomicOr(status,1u);
        return;
    }
    if(selected_pair.role!=LIE_IQ2_PAIR_HEAD)return;
    const int32_t expert_id=selected_pair.expert;
    const uint32_t first=selected_pair.first,count=128u;
#else
    const int32_t expert_id=__ldg(items+3u*item);
    const uint32_t first=(uint32_t)__ldg(items+3u*item+1u);
    const uint32_t count=(uint32_t)__ldg(items+3u*item+2u);
    if(!count||count>route_tile) {
        if(tid==0)atomicOr(status,1u);
        return;
    }
#if defined(LIE_IQ2_ROW_LARGE_ROW_PARTITION) && LIE_IQ2_ROW_LARGE_ROW_PARTITION
    if(lie_iq2_large_partition_tile(count,blockIdx.z)!=ACTIVE_ROWS)return;
#else
#if defined(LIE_IQ2_ROW_M8_SPLIT) && LIE_IQ2_ROW_M8_SPLIT
    if(lie_spark_iq2_row_bucket(count)!=16u||
        lie_iq2_m8_owner(expert_id,count)!=ACTIVE_ROWS)return;
#else
    if(lie_spark_iq2_row_bucket(count)!=ACTIVE_ROWS)return;
#endif
#endif
#endif
    // Bucket ownership proves count>BM-16: every allocated M16 accumulator
    // has useful rows. Its MMA/epilogue tile guard is redundant; individual
    // output stores still require active[r], including the last partial tile.

#if defined(LIE_SPARK_IQ2_PREFILL_SMALL_ITEMS) && LIE_SPARK_IQ2_PREFILL_SMALL_ITEMS
    if constexpr(PIPELINED&&PACKED&&BN==64&&!SHARED&&TILE_K==32) {
        if constexpr(BM==32) {
            if(route_tile!=64u||groups_per_item!=1u||lie_spark_iq2_item_rows(count)!=32u)return;
        } else if constexpr(BM==64) {
            if(route_tile==64u&&lie_spark_iq2_item_rows(count)==32u)return;
        }
    }
#endif
    const uint32_t out_first=blockIdx.x*BN;
#if defined(LIE_IQ2_ROW_FULL_OUTPUT) && LIE_IQ2_ROW_FULL_OUTPUT
    static_assert((BM==48||BM==64)&&BN==128&&TILE_K==128&&THREADS==256,
        "Complete IQ2 columns require the validated large K128 parent");
#elif defined(LIE_IQ2_ROW_SMALL_FULL_OUTPUT) && LIE_IQ2_ROW_SMALL_FULL_OUTPUT
    static_assert((BM==16||BM==32)&&BN==128&&TILE_K==32&&THREADS==128,
        "Complete small IQ2 columns require the original four-warp K32 parent");
#endif
#if defined(LIE_IQ2_ROW_READONLY_ROUTES) && LIE_IQ2_ROW_READONLY_ROUTES
#if defined(LIE_IQ2_ROW_LARGE_N64_K64) && LIE_IQ2_ROW_LARGE_N64_K64
    static_assert((BM==48||BM==64)&&BN==64&&TILE_K==64&&THREADS==256,
#elif defined(LIE_IQ2_ROW_LARGE_ROW_PARTITION) && LIE_IQ2_ROW_LARGE_ROW_PARTITION
    static_assert((BM==16||BM==32)&&BN==128&&TILE_K==128&&THREADS==256,
#else
    static_assert((BM==48||BM==64)&&BN==128&&TILE_K==128&&THREADS==256,
#endif
        "Private readonly routes require the original large K128 consumer");
#if defined(LIE_IQ2_ROW_LARGE_ROW_PARTITION) && LIE_IQ2_ROW_LARGE_ROW_PARTITION
    const iq2_readonly_members route{members,first+group_offset,count-group_offset,route_tile-group_offset};
    const iq2_readonly_active active{count-group_offset,route_tile-group_offset};
#else
    const iq2_readonly_members route{members,first,count,route_tile};
    const iq2_readonly_active active{count,route_tile};
#endif
#if defined(LIE_IQ2_ROW_WARP_INPUT_ROWS) && LIE_IQ2_ROW_WARP_INPUT_ROWS
#if defined(LIE_IQ2_ROW_WARP_INPUT_OFFSETS) && LIE_IQ2_ROW_WARP_INPUT_OFFSETS
#define LIE_IQ2_QUEUE_ROUTE_X queue_iq2_warp_offset_x_tile_uncommitted
#else
#define LIE_IQ2_QUEUE_ROUTE_X queue_iq2_warp_input_x_tile_uncommitted
#endif
#else
#define LIE_IQ2_QUEUE_ROUTE_X queue_iq2_readonly_route_x_tile_uncommitted
#endif
#else
    __shared__ uint32_t route[BM],active[BM];
#define LIE_IQ2_QUEUE_ROUTE_X queue_route_x_tile_uncommitted
#endif
#if defined(LIE_IQ2_ROW_CACHE_X_ADDRESS) && LIE_IQ2_ROW_CACHE_X_ADDRESS
    // Only large consumers use the cache. Small-row producers and every
    // floating operand, route and output index retain their original path.
    static_assert(BM<48||(BM<=64&&BN==128&&TILE_K==32),
        "Private large-row address cache reserves the original19456-byte ring");
    static_assert(BM<48||X_STAGES*BM*TILE_K*2u+W_STAGES*HEADER_BYTES+
        X_STAGES*PAYLOAD_BYTES<=19456u,"Address cache must not overlap live operand rings");
    extern __shared__ __align__(32) unsigned char address_cache_bytes[];
    // One common512-byte tail serves both inlined M48/M64 branches. Separate
    // static arrays would reserve both branch extents in the same CTA.
    uint64_t *input_offsets=reinterpret_cast<uint64_t *>(address_cache_bytes+19456u);
#endif
#if !defined(LIE_IQ2_ROW_READONLY_ROUTES) || !LIE_IQ2_ROW_READONLY_ROUTES
    for(uint32_t r=(uint32_t)tid;r<BM;r+=THREADS) {
        const uint32_t offset=group_offset+r;
        active[r]=offset<count&&offset<route_tile;
        route[r]=0u;
        if(active[r])route[r]=(uint32_t)__ldg(members+first+offset);
#if defined(LIE_IQ2_ROW_CACHE_X_ADDRESS) && LIE_IQ2_ROW_CACHE_X_ADDRESS
        if constexpr(BM>=48)
            input_offsets[r]=(uint64_t)(route[r]/top_k)*input_stride;
#endif
    }
    __syncthreads();
#endif
    const uint32_t available=count>group_offset?count-group_offset:0u;
    const uint32_t active_rows=available<route_tile-group_offset?available:route_tile-group_offset;
    if(shared_expert_id&&expert_id==(int32_t)shared_expert_id) {
        if constexpr(SHARED) {
            extern __shared__ __align__(32) unsigned char shared_q8_bytes[];
            shared_q8_prefill<PIPELINED,BM,BN,true>(x,shared_w0,shared_w1,output,
                route,active,active_rows,physical_k,input_stride,top_k,0u,
                output_rows,out_first,1u,swiglu_limit,shared_q8_bytes);
            return;
        }
        else {
#if defined(LIE_IQ2_ROW_PAIR_OUTPUT_STORES) && LIE_IQ2_ROW_PAIR_OUTPUT_STORES
#if defined(LIE_IQ2_ROW_SMALL_PAIR_OUTPUT) && LIE_IQ2_ROW_SMALL_PAIR_OUTPUT
            static_assert(BN==128&&(BM==16||BM==32),"Private small-row paired stores");
#else
            static_assert(BN==128&&(BM==48||BM==64),"Private large-row paired stores");
#endif
            for(int at=tid;at<BM*(BN/2);at+=THREADS) {
                const uint32_t r=(uint32_t)at/(BN/2);
                const uint32_t col=out_first+2u*((uint32_t)at%(BN/2));
#if defined(LIE_IQ2_ROW_FULL_OUTPUT) && LIE_IQ2_ROW_FULL_OUTPUT || \
    (defined(LIE_IQ2_ROW_SMALL_FULL_OUTPUT) && LIE_IQ2_ROW_SMALL_FULL_OUTPUT)
                if(active[r])
#else
                if(active[r]&&col+1u<output_rows)
#endif
                    reinterpret_cast<uint32_t *>(output)[
                        ((uint64_t)route[r]*output_rows+col)/2u]=0u;
            }
#else
            for(int at=tid;at<BM*BN;at+=THREADS) {
                const uint32_t r=(uint32_t)at/BN;
                const uint32_t col=out_first+(uint32_t)at%BN;
#if defined(LIE_IQ2_ROW_FULL_OUTPUT) && LIE_IQ2_ROW_FULL_OUTPUT || \
    (defined(LIE_IQ2_ROW_SMALL_FULL_OUTPUT) && LIE_IQ2_ROW_SMALL_FULL_OUTPUT)
                if(active[r])
#else
                if(active[r]&&col<output_rows)
#endif
                    output[(uint64_t)route[r]*output_rows+col]=__float2bfloat16_rn(0.f);
            }
#endif
            return;
        }
    }
    if(expert_id<0||(uint32_t)expert_id>=experts) {
        if(tid==0)atomicOr(status,1u);
        return;
    }

    const uint64_t row_bytes=(uint64_t)(physical_k/256u)*66u;
    const uint8_t *expert_gate=PACKED?nullptr:gate_weights+(uint64_t)(uint32_t)expert_id*output_rows*row_bytes;
    const uint8_t *expert_up=PACKED?nullptr:up_weights+(uint64_t)(uint32_t)expert_id*output_rows*row_bytes;
    const uint8_t *expert_packed=packed_weights?
        packed_weights+(uint64_t)(uint32_t)expert_id*(output_rows/32u)*(physical_k/256u)*iq2_tile_bytes:nullptr;
#if defined(LIE_IQ2_ROW_NIBBLE_PAYLOAD) && LIE_IQ2_ROW_NIBBLE_PAYLOAD
    static_assert(BM>=48&&BM<=64&&NT==2&&THREADS==256,
        "Separate nibble payload requires the complete large-row consumer");
    const uint8_t *expert_nibbles=nibble_weights+
        (uint64_t)(uint32_t)expert_id*(output_rows/32u)*(physical_k/256u)*8192u;
#endif
    extern __shared__ __align__(32) unsigned char shared_bytes[];
#if defined(LIE_IQ2_ROW_SHARED_COEFFICIENTS) && LIE_IQ2_ROW_SHARED_COEFFICIENTS
    static_assert(BM<48||(BM<=64&&BN==128&&TILE_K==32&&THREADS==256),
        "Private coefficient cache requires the complete N128 large consumer");
    static_assert(BM<48||X_STAGES*BM*TILE_K*2u+W_STAGES*HEADER_BYTES+
        X_STAGES*PAYLOAD_BYTES<=LIE_IQ2_COEFFICIENT_OFFSET,
        "Coefficient tail must not overlap any live compressed/input ring");
    uint32_t *shared_coefficients=reinterpret_cast<uint32_t *>(
        shared_bytes+LIE_IQ2_COEFFICIENT_OFFSET);
#endif
    __nv_bfloat16 *sx=reinterpret_cast<__nv_bfloat16*>(shared_bytes);
    constexpr int x_stages=PIPELINED?X_STAGES:1;
    uint8_t *header_ring=reinterpret_cast<uint8_t*>(sx+x_stages*BM*TILE_K);
    uint8_t *payload_ring=header_ring+W_STAGES*HEADER_BYTES;
    uint8_t *compressed_gate=payload_ring,*compressed_up=payload_ring;
#if defined(LIE_IQ2_ROW_M8_TRANSPOSE) && LIE_IQ2_ROW_M8_TRANSPOSE
    float gate_acc[2][4]={},up_acc[2][4]={};
#else
    lie_spark_decode::tile16<true,NT> gate_acc[MT],up_acc[MT];
    for(int mi=0;mi<MT;++mi) {gate_acc[mi].clear();up_acc[mi].clear();}
#endif

#if defined(LIE_IQ2_ROW_REGISTER_HEADERS) && LIE_IQ2_ROW_REGISTER_HEADERS
    // Each K256 header supplies eight K32 slices. Refresh only after the
    // original cp.async wait/barrier; retain its exact F16->F32 value.
#if defined(LIE_IQ2_ROW_REGISTER_HEADERS_SMALL16) && LIE_IQ2_ROW_REGISTER_HEADERS_SMALL16
    static_assert(NT==4&&BM==16&&BN==128&&THREADS==128,
        "Private small16 header cache");
#else
    static_assert(NT==2&&BM>=48&&BM<=64,"Private large-row header cache");
#endif
    float cached_headers[NT][2]={};
#endif
#if defined(LIE_IQ2_ROW_WARP_INPUT_OFFSETS) && LIE_IQ2_ROW_WARP_INPUT_OFFSETS
    static_assert(BM>=48&&BM<=64&&TILE_K==128&&THREADS==256,
        "Checked input offsets retain the original readonly K128 geometry");
    // Every warp reads the same immutable64 routes, hence the votes agree
    // across the CTA. The predicate dies before either complete stage loop.
    const iq2_warp_input_offset_cache input_offset_cache(route,top_k,input_stride,(uint32_t)lane);
    if(input_offset_cache.compact) {
#define LIE_IQ2_INPUT_PRECOMPUTED true
#include "iq2_streamed_pipeline_body.cuh"
#undef LIE_IQ2_INPUT_PRECOMPUTED
    } else {
#define LIE_IQ2_INPUT_PRECOMPUTED false
#include "iq2_streamed_pipeline_body.cuh"
#undef LIE_IQ2_INPUT_PRECOMPUTED
    }
#else
#include "iq2_streamed_pipeline_body.cuh"
#endif
#if defined(LIE_IQ2_ROW_M8_TRANSPOSE) && LIE_IQ2_ROW_M8_TRANSPOSE
    // MMA rows are output columns and columns are routed input rows. Preserve
    // the original member-major output contract and the original SwiGLU/RNE.
    #pragma unroll
    for(unsigned j=0;j<2u;++j)
        #pragma unroll
        for(unsigned v=0;v<4u;++v) {
            const unsigned r=lie_iq2_m8_input_row((unsigned)lane,v);
            const unsigned col=out_first+lie_iq2_m8_output_col((unsigned)wn,j,(unsigned)lane,v);
            if(active[r]&&col<output_rows)
                output[(size_t)route[r]*output_rows+col]=__float2bfloat16_rn(
                    swiglu(gate_acc[j][v],up_acc[j][v],swiglu_limit));
        }
#else
    for(int mi=0;mi<MT;++mi)
        #pragma unroll
        for(int j=0;j<NT;++j)
            #pragma unroll
            for(int h=0;h<2;++h) {
                const uint32_t r=(uint32_t)(wm*(BM/WM)+mi*16+(lane>>2)+h*8);
                const uint32_t col=out_first+(uint32_t)(wn*(BN/WN)+j*8+(lane&3)*2);
#if defined(LIE_IQ2_ROW_PAIR_OUTPUT_STORES) && LIE_IQ2_ROW_PAIR_OUTPUT_STORES
                // The private entry fixes even N640 and full N128 tiles; its
                // owner requires four-byte output alignment. Both elements
                // keep their original SwiGLU and independent RN-even boundary.
#if defined(LIE_IQ2_ROW_FULL_OUTPUT) && LIE_IQ2_ROW_FULL_OUTPUT || \
    (defined(LIE_IQ2_ROW_SMALL_FULL_OUTPUT) && LIE_IQ2_ROW_SMALL_FULL_OUTPUT)
                if(active[r]) {
#else
                if(active[r]&&col+1u<output_rows) {
#endif
                    const float low=swiglu(gate_acc[mi].acc[j][2*h],
                        up_acc[mi].acc[j][2*h],swiglu_limit);
                    const float high=swiglu(gate_acc[mi].acc[j][2*h+1],
                        up_acc[mi].acc[j][2*h+1],swiglu_limit);
                    reinterpret_cast<uint32_t *>(output)[
                        ((size_t)route[r]*output_rows+col)/2u]=lie_iq2_pair_rne::pack(low,high);
                }
#else
                #pragma unroll
                for(int v=0;v<2;++v)
#if defined(LIE_IQ2_ROW_FULL_OUTPUT) && LIE_IQ2_ROW_FULL_OUTPUT || \
    (defined(LIE_IQ2_ROW_SMALL_FULL_OUTPUT) && LIE_IQ2_ROW_SMALL_FULL_OUTPUT)
                if(active[r]) {
#else
                if(active[r]&&col+(uint32_t)v<output_rows) {
#endif
                    const size_t index=(size_t)route[r]*output_rows+col+v;
                    const float activated=swiglu(gate_acc[mi].acc[j][2*h+v],
                        up_acc[mi].acc[j][2*h+v],swiglu_limit);
                    output[index]=__float2bfloat16_rn(activated);
                }
#endif
            }

#endif
#undef LIE_IQ2_QUEUE_ROW_SLICE
#undef LIE_IQ2_QUEUE_ROUTE_X
