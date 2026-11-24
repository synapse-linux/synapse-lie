/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_GRID8_MAP_H
#define LIE_QUALIFICATION_SSM_GRID8_MAP_H
#include "lie/qwen_ssm_grid.h"
#if defined(__HIPCC__) || defined(__HIP__)
#define LIE_SSM_GRID8_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_SSM_GRID8_INLINE static inline
#endif
/* Private fixed 16x64 dispatch. Only block ownership changes: no dot-product,
 * precision, original tensor layout, allocation, stream or model policy change. */
LIE_SSM_GRID8_INLINE lie_ssm_grid_tile lie_ssm_grid8_fixed_unchecked(
        uint32_t block_x, uint32_t block_y) {
    const lie_ssm_grid_tile out = {
        (block_y & 56u) | (block_x & 7u),
        ((block_y & 7u) << 1u) | (block_x >> 3u)};
    return out;
}
#undef LIE_SSM_GRID8_INLINE
static inline bool lie_ssm_grid8_fixed_map(uint32_t grid_x, uint32_t grid_y,
        uint32_t block_x, uint32_t block_y, lie_ssm_grid_tile *out) {
    if (!out || grid_x != 16 || grid_y != 64 || block_x >= grid_x || block_y >= grid_y)
        return false;
    *out = lie_ssm_grid8_fixed_unchecked(block_x, block_y);
    return true;
}
#endif
