/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_SSM_GRID_H
#define LIE_QWEN_SSM_GRID_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct { uint32_t feature,token; } lie_ssm_grid_tile;

/* A bijection of the fixed 16 token x 64 feature grid. Admission checks the
 * complete shape before enqueue; the device has no gridDim operand or query.
 * This permutes block ownership only, never a dot product's operation order. */
#if defined(__HIPCC__) || defined(__HIP__)
#define LIE_SSM_GRID_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_SSM_GRID_INLINE static inline
#endif
LIE_SSM_GRID_INLINE lie_ssm_grid_tile lie_ssm_grid4_fixed_unchecked(
        uint32_t block_x,uint32_t block_y) {
    const lie_ssm_grid_tile out={
        (block_y & 60u) | (block_x & 3u),
        ((block_y & 3u) << 2u) | (block_x >> 2u)};
    return out;
}
/* One packed PP2048 input: [128-token tile][K64 stage][token][column].
 * The matrix owner admits the full K2560 surface before using this map. */
LIE_SSM_GRID_INLINE size_t lie_ssm_packed_panel_offset(size_t panel,
        size_t token_in_panel, size_t column_in_panel) {
    return (panel * 128u + token_in_panel) * 64u + column_in_panel;
}
LIE_SSM_GRID_INLINE size_t lie_ssm_packed_input_offset(size_t token,
        size_t column, size_t width) {
    const size_t panel = (token / 128u) * (width / 64u) + column / 64u;
    return lie_ssm_packed_panel_offset(panel, token % 128u, column % 64u);
}
#undef LIE_SSM_GRID_INLINE

/* Checked CPU policy/oracle entry; refusal leaves the output unchanged. */
static inline bool lie_ssm_grid4_fixed_map(uint32_t grid_x,uint32_t grid_y,
        uint32_t block_x,uint32_t block_y,lie_ssm_grid_tile *out) {
    if (!out || grid_x!=16 || grid_y!=64 || block_x>=grid_x || block_y>=grid_y)
        return false;
    *out=lie_ssm_grid4_fixed_unchecked(block_x,block_y);
    return true;
}
#endif
