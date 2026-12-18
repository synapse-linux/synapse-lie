// SPDX-License-Identifier: MIT AND Apache-2.0
// Original route-x transport from q2_expert_prefill_helpers.cuh, with borrowed
// immutable member views instead of CTA copies. No floating-point operation
// changes. Retain third_party/tensorfold-v061-path/{LICENSE,NOTICE}.
#include "cuda_spark_iq2_readonly_routes.h"
struct iq2_readonly_active {
    uint32_t count,limit;
    __device__ __forceinline__ uint32_t operator[](uint32_t row) const {
        return lie_iq2_readonly_row_active(count,limit,row);
    }
};
struct iq2_readonly_members {
    const int32_t *members;
    uint32_t first,count,limit;
    __device__ __forceinline__ uint32_t operator[](uint32_t row) const {
        // Preserve the original zero for inactive rows without reading them.
        return lie_iq2_readonly_row_active(count,limit,row)?
            (uint32_t)__ldg(members+lie_iq2_readonly_member_index(first,row)):0u;
    }
};
template<int BM,int THREADS,int TILE_K>
__device__ __forceinline__ void queue_iq2_readonly_route_x_tile_uncommitted(
    const __nv_bfloat16 *x,__nv_bfloat16 *destination,iq2_readonly_members route,
    iq2_readonly_active active,uint32_t logical_k,uint32_t input_stride,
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
        async_copy_16(destination+lie_spark_decode::activation_at<true>(
            (int)r,(int)(col-k0),TILE_K),source,bytes);
    }
}
