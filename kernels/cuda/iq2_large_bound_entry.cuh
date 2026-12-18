// SPDX-License-Identifier: MIT AND Apache-2.0
// Derived from iq2_pair_rne_prefill.cuh and iq2_streamed_row_tiles.cuh;
// upstream provenance remains in qwen4exp_q2_experts.cu. Only the large
// consumer changes: compact M48/M64 share eight column warps and compressed rings.
// Original weight reconstruction, BF16 boundaries and K/MMA order remain.
// Derived variant: bind only route_tile and iq2_tile_bytes; no new decoder.
#if defined(LIE_IQ2_ROW_LARGE_SPLIT) && LIE_IQ2_ROW_LARGE_SPLIT
template<unsigned ACTIVE_ROWS>
#endif
__global__ void iq2_gate_up_large_bound_prefill(
    const __nv_bfloat16 *__restrict__ x,const uint8_t *__restrict__ gate_weights,
    const uint8_t *__restrict__ up_weights,const uint8_t *__restrict__ packed_weights,
    const int32_t *__restrict__ items,
    const int32_t *__restrict__ members,const int32_t *__restrict__ counts,
    __nv_bfloat16 *__restrict__ output,uint32_t output_rows_arg,uint32_t physical_k_arg,
    uint32_t input_stride,uint32_t top_k_arg,uint32_t experts_arg,uint32_t shared_expert_id_arg,
    float swiglu_limit,uint32_t route_tile_runtime,uint32_t groups_per_item,uint32_t *status,const uint8_t *shared_w0,
    const uint8_t *shared_w1,uint32_t iq2_tile_bytes_runtime) {
    // The C17 owner admits only the original compact64/4224-byte route. Keep
    // the retained 21-argument private ABI for exact graph substitution.
    constexpr uint32_t route_tile=64u,iq2_tile_bytes=4224u;
    (void)route_tile_runtime;(void)iq2_tile_bytes_runtime;
#if defined(LIE_IQ2_ROW_M48_PERSISTENT) && LIE_IQ2_ROW_M48_PERSISTENT
    if constexpr(ACTIVE_ROWS==48u) {
        const uint32_t size=(uint32_t)__ldg(counts);
        if(__ldg(counts+2)||!lie_iq2_m48_count_valid(size)) {
            if(!threadIdx.x)atomicOr(status,1u);
            return;
        }
        // Uniform item choice: all lanes enter/retire every shared-ring use.
        // The original C17 plan capacity is independent of this smaller grid.
        #pragma unroll 1
        for(uint32_t iteration=0u;;++iteration) {
            const uint32_t selected=lie_iq2_m48_item(blockIdx.y,iteration);
            if(selected>=size)break;
            const uint32_t count=(uint32_t)__ldg(items+3u*selected+2u);
            if(!count||count>route_tile) {
                if(!threadIdx.x)atomicOr(status,1u);
                continue;
            }
            if(lie_iq2_large_split_bucket(count)==48u) {
                iq2_gate_up_m48_persistent_item<48u>(
                    x,gate_weights,up_weights,packed_weights,items,members,counts,output,
                    640u,2560u,input_stride,11u,512u,512u,swiglu_limit,route_tile,
                    groups_per_item,status,shared_w0,shared_w1,iq2_tile_bytes,selected);
                // Retire all per-item shared reads before a following item.
                __syncthreads();
            }
        }
        return;
    }
#endif
    const uint32_t item=blockIdx.y;
    if(__ldg(counts+2)||(uint32_t)__ldg(counts)>gridDim.y) {
        if(threadIdx.x==0)atomicOr(status,1u);
        return;
    }
    if(item>=(uint32_t)__ldg(counts))return;
    const uint32_t count=(uint32_t)__ldg(items+3u*item+2u);
    if(!count||count>route_tile) {
        if(threadIdx.x==0)atomicOr(status,1u);
        return;
    }
    if(count<=32u)return;
    // Count is block-uniform. Both branches use all256 threads at every
    // barrier. M48 assigns three M16 accumulators per warp; M64 assigns four.
#if defined(LIE_IQ2_ROW_LARGE_SPLIT) && LIE_IQ2_ROW_LARGE_SPLIT
    static_assert(ACTIVE_ROWS==48u||ACTIVE_ROWS==64u,"Large split owns exactly M48/M64");
    if(lie_iq2_large_split_bucket(count)!=ACTIVE_ROWS)return;
    if constexpr(ACTIVE_ROWS==48u) {
        iq2_gate_up_streamed_row_item<48u,true,true>(
            x,gate_weights,up_weights,packed_weights,items,members,counts,output,
            640u,2560u,input_stride,11u,512u,512u,swiglu_limit,route_tile,
            groups_per_item,status,shared_w0,shared_w1,iq2_tile_bytes);
    } else {
        iq2_gate_up_streamed_row_item<64u,true>(
            x,gate_weights,up_weights,packed_weights,items,members,counts,output,
            640u,2560u,input_stride,11u,512u,512u,swiglu_limit,route_tile,
            groups_per_item,status,shared_w0,shared_w1,iq2_tile_bytes);
    }
#elif defined(LIE_IQ2_ROW_FIXED_STRIDE) && LIE_IQ2_ROW_FIXED_STRIDE
    // One CTA-uniform choice before the pipeline. A constant integral tag
    // exposes the common input stride to the unchanged inlined row body;
    // the runtime-valued instantiation preserves every padded/wide address.
    // Neither path caches/truncates offsets or changes any numerical work.
    const auto consume=[&](auto stride) {
        // libstdc++'s integral_constant conversion is host-only under the
        // retained NVCC flags. Read its static value without calling it.
        uint32_t selected_stride;
        if constexpr(std::is_same<decltype(stride),uint32_t>::value)
            selected_stride=stride;
        else selected_stride=decltype(stride)::value;
        if(count<=48u) {
            iq2_gate_up_streamed_row_item<48u,true,true>(
                x,gate_weights,up_weights,packed_weights,items,members,counts,output,
                640u,2560u,selected_stride,11u,512u,512u,swiglu_limit,route_tile,
                groups_per_item,status,shared_w0,shared_w1,iq2_tile_bytes);
        } else {
            iq2_gate_up_streamed_row_item<64u,true>(
                x,gate_weights,up_weights,packed_weights,items,members,counts,output,
                640u,2560u,selected_stride,11u,512u,512u,swiglu_limit,route_tile,
                groups_per_item,status,shared_w0,shared_w1,iq2_tile_bytes);
        }
    };
    if(lie_iq2_fixed_stride_matches(input_stride))
        consume(std::integral_constant<uint32_t,LIE_IQ2_FIXED_INPUT_STRIDE>{});
    else consume(input_stride);
#else
    if(count<=48u) {
        iq2_gate_up_streamed_row_item<48u,true,true>(
            x,gate_weights,up_weights,packed_weights,items,members,counts,output,
            640u,2560u,input_stride,11u,512u,512u,swiglu_limit,route_tile,
            groups_per_item,status,shared_w0,shared_w1,iq2_tile_bytes);
    } else {
        iq2_gate_up_streamed_row_item<64u,true>(
            x,gate_weights,up_weights,packed_weights,items,members,counts,output,
            640u,2560u,input_stride,11u,512u,512u,swiglu_limit,route_tile,
            groups_per_item,status,shared_w0,shared_w1,iq2_tile_bytes);
    }
#endif
}

static cudaError_t prepare_iq2_large_bound(void) {
    // Variant-specific activation/payload banks and two original K256 headers.
#if defined(LIE_IQ2_ROW_M48_K128) && LIE_IQ2_ROW_M48_K128
    constexpr int shared_bytes=LIE_IQ2_M48_K128_SHARED_BYTES;
#elif defined(LIE_IQ2_ROW_LARGE_K128) && LIE_IQ2_ROW_LARGE_K128
    constexpr int shared_bytes=LIE_IQ2_LARGE_K128_SHARED_BYTES;
#elif defined(LIE_IQ2_ROW_LARGE_K64) && LIE_IQ2_ROW_LARGE_K64
    constexpr int shared_bytes=LIE_IQ2_LARGE_K64_SHARED_BYTES;
#else
    constexpr int shared_bytes=19456;
#endif
#if defined(LIE_IQ2_ROW_LARGE_SPLIT) && LIE_IQ2_ROW_LARGE_SPLIT
    // Preserve the parent's shared reservation even for the shorter bucket.
    const auto prepare=[](auto kernel) {
        cudaError_t code=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes);
        if(code!=cudaSuccess)return code;
        cudaFuncAttributes attrs{};
        code=cudaFuncGetAttributes(&attrs,kernel);
        if(code!=cudaSuccess||attrs.maxThreadsPerBlock<256||attrs.maxDynamicSharedSizeBytes<shared_bytes)
            return code!=cudaSuccess?code:cudaErrorInvalidConfiguration;
        return cudaSuccess;
    };
    cudaError_t code=prepare(iq2_gate_up_large_bound_prefill<48u>);
    if(code!=cudaSuccess)return code;
    return prepare(iq2_gate_up_large_bound_prefill<64u>);
#else
    cudaError_t code=cudaFuncSetAttribute(iq2_gate_up_large_bound_prefill,
        cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes);
    if(code!=cudaSuccess)return code;
    cudaFuncAttributes attrs={};
    code=cudaFuncGetAttributes(&attrs,iq2_gate_up_large_bound_prefill);
    if(code!=cudaSuccess||attrs.maxThreadsPerBlock<256||
       attrs.maxDynamicSharedSizeBytes<shared_bytes)
        return code!=cudaSuccess?code:cudaErrorInvalidConfiguration;
    return cudaSuccess;
#endif
}
