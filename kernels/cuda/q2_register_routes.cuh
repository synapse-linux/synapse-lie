// SPDX-License-Identifier: MIT AND Apache-2.0
// Included inside the caller's private CUDA namespace after original helpers.
#include "cuda_spark_q2_route_window.h"
struct q2_active_route_view {
    lie_spark_q2_route_window window;
    __device__ uint32_t operator[](uint32_t row)const {
        return lie_spark_q2_route_active(window,row);
    }
};
struct q2_warp_route_registers {
    uint32_t low,high;
    __device__ q2_warp_route_registers(const int32_t *members,uint32_t first,
        lie_spark_q2_route_window window) {
        const uint32_t lane=threadIdx.x&31u;
        low=lie_spark_q2_route_member(window,members,first,lane);
        high=lie_spark_q2_route_member(window,members,first,lane+32u);
    }
    /* Caller proves full-warp participation and warp-uniform row/32.
     * Both activation mappings and both output mappings are checked on CPU;
     * output lookups are explicitly hoisted before per-lane store guards. */
    __device__ uint32_t operator[](uint32_t row)const {
        return __shfl_sync(0xffffffffu,(row&32u)?high:low,row&31u);
    }
};
#if defined(LIE_Q2_FULL128) && LIE_Q2_FULL128
/* Four words per lane cover all128 members. A two-word route silently aliases
 * rows64..127 to rows0..63, even when activation/output tiles are enlarged. */
struct q2_warp_route_registers128 {
    uint32_t q0,q1,q2,q3;
    __device__ q2_warp_route_registers128(const int32_t *members,uint32_t first,
        lie_spark_q2_route_window window) {
        const uint32_t lane=threadIdx.x&31u;
        q0=lie_spark_q2_route_member(window,members,first,lane);
        q1=lie_spark_q2_route_member(window,members,first,lane+32u);
        q2=lie_spark_q2_route_member(window,members,first,lane+64u);
        q3=lie_spark_q2_route_member(window,members,first,lane+96u);
    }
    __device__ uint32_t operator[](uint32_t row)const {
        const uint32_t word=(row&64u)?((row&32u)?q3:q2):((row&32u)?q1:q0);
        return __shfl_sync(0xffffffffu,word,row&31u);
    }
};
template<int BM> struct q2_pair128_route_type {using type=q2_warp_route_registers;};
template<> struct q2_pair128_route_type<128> {using type=q2_warp_route_registers128;};
template<int BM,int THREADS,int TILE_K>
__device__ __forceinline__ void queue_route_x_tile_uncommitted(
    const __nv_bfloat16 *x,__nv_bfloat16 *destination,
    q2_warp_route_registers128 route,q2_active_route_view active,
    uint32_t logical_k,uint32_t input_stride,uint32_t top_k,
    uint32_t input_per_route,uint32_t k0,int tid) {
    static_assert(BM==128&&THREADS==256&&TILE_K==32,
        "Full pairs require four register banks and eight complete copy warps");
    for(int at=tid;at<BM*TILE_K/8;at+=THREADS) {
        const uint32_t r=(uint32_t)at/(TILE_K/8);
        const uint32_t col=k0+((uint32_t)at%(TILE_K/8))*8u;
        const bool valid=active[r]&&col<logical_k;
        const uint32_t input_row=input_per_route?route[r]:route[r]/top_k;
        const __nv_bfloat16 *source=valid?x+(uint64_t)input_row*input_stride+col:x;
        const uint32_t remaining=valid?logical_k-col:0u;
        const int bytes=(int)(remaining>=8u?16u:remaining*2u);
        async_copy_16(destination+lie_spark_decode::activation_at<true>(
            (int)r,(int)(col-k0),TILE_K),source,bytes);
    }
}
#endif
template<int BM,int THREADS,int TILE_K>
__device__ __forceinline__ void queue_route_x_tile_uncommitted(
    const __nv_bfloat16 *x,__nv_bfloat16 *destination,
    q2_warp_route_registers route,q2_active_route_view active,
    uint32_t logical_k,uint32_t input_stride,uint32_t top_k,
    uint32_t input_per_route,uint32_t k0,int tid) {
#if defined(LIE_Q2_ACTIVE_ROW_TILES) && LIE_Q2_ACTIVE_ROW_TILES
#if defined(LIE_Q2_PREFILL_N256_W16) && LIE_Q2_PREFILL_N256_W16
    static_assert(LIE_Q2_PREFILL_N256==1&&
        (BM==16||BM==32||BM==48||BM==64)&&THREADS==512&&TILE_K==32,
        "Private N256 W16 copies use complete participating warps");
#elif defined(LIE_Q2_WIDE_COLUMNS) && LIE_Q2_WIDE_COLUMNS
    static_assert((BM==16||BM==32||BM==48||BM==64)&&THREADS==512&&TILE_K==32,
        "Private wide columns require sixteen complete participating warps");
#else
    static_assert((BM==16||BM==32||BM==48||BM==64)&&THREADS==256&&TILE_K==32,
        "Private row tiles require full participating copy warps");
#endif
#else
    static_assert(BM==64&&THREADS==256&&(TILE_K==32||TILE_K==64),
        "Register routes require full participating warps and uniform row half");
#endif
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
