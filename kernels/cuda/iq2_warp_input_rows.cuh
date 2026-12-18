// SPDX-License-Identifier: MIT AND Apache-2.0
// Derived from iq2_readonly_routes.cuh's immutable-row transport. Preserve
// cp.async addresses, swizzle, byte width, validity and publication protocol.
// Retain third_party/tensorfold-v061-path/{LICENSE,NOTICE}.
#include "cuda_spark_iq2_warp_input_rows.h"
struct iq2_warp_input_rows {
    uint32_t first,second;
    __device__ __forceinline__ iq2_warp_input_rows(iq2_readonly_members route,
        uint32_t top_k,uint32_t lane):
        first(route[lane]/top_k),second(route[lane+32u]/top_k) {}
    __device__ __forceinline__ uint32_t input_row(uint32_t row) const {
        const uint32_t owned=lie_iq2_warp_input_bank(row)?second:first;
        return __shfl_sync(0xffffffffu,owned,lie_iq2_warp_input_lane(row));
    }
};
template<int BM,int THREADS,int TILE_K>
__device__ __forceinline__ void queue_iq2_warp_input_x_tile_uncommitted(
    const __nv_bfloat16 *x,__nv_bfloat16 *destination,const iq2_warp_input_rows &rows,
    iq2_readonly_active active,uint32_t logical_k,uint32_t input_stride,
    uint32_t k0,int tid) {
#if defined(LIE_IQ2_ROW_LARGE_N64_K64) && LIE_IQ2_ROW_LARGE_N64_K64
    static_assert((BM==48||BM==64)&&THREADS==256&&TILE_K==64,
#elif defined(LIE_IQ2_ROW_LARGE_ROW_PARTITION) && LIE_IQ2_ROW_LARGE_ROW_PARTITION
    static_assert((BM==16||BM==32)&&THREADS==256&&TILE_K==128,
#else
    static_assert((BM==48||BM==64)&&THREADS==256&&TILE_K==128,
#endif
        "Private warp input rows require complete K128 copy warps");
    for(int at=tid;at<BM*TILE_K/8;at+=THREADS) {
        const uint32_t row=(uint32_t)at/(TILE_K/8);
        const uint32_t col=k0+((uint32_t)at%(TILE_K/8))*8u;
        const uint32_t input_row=rows.input_row(row);
        const bool valid=active[row]&&col<logical_k;
        const __nv_bfloat16 *source=valid?x+(uint64_t)input_row*input_stride+col:x;
        const uint32_t remaining=valid?logical_k-col:0u;
        const int bytes=(int)(remaining>=8u?16u:remaining*2u);
        async_copy_16(destination+lie_spark_decode::activation_at<true>(
            (int)row,(int)(col-k0),TILE_K),source,bytes);
    }
}
