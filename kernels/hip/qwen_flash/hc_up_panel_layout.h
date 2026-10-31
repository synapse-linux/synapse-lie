/* SPDX-License-Identifier: MIT */
/* Private original-F16 HC-up delivery coordinates. No floating-point
 * conversion, allocation, model selection or kernel launch occurs here.
 * Scope: reached M10240/K320, four gate streams, BM256/K32 panels. */
#ifndef LIE_HIP_QWEN_HC_UP_PANEL_LAYOUT_H
#define LIE_HIP_QWEN_HC_UP_PANEL_LAYOUT_H
#include <stdint.h>

enum {
    LIE_HC_UP_PANEL_ROWS = 10240,
    LIE_HC_UP_PANEL_K = 320,
    LIE_HC_UP_PANEL_STREAMS = 4,
    LIE_HC_UP_PANEL_HIDDEN = 2560,
    LIE_HC_UP_PANEL_TILE_ROWS = 256,
    LIE_HC_UP_PANEL_TILE_K = 32,
    LIE_HC_UP_PANEL_K_TILES = 10,
    LIE_HC_UP_PANEL_ELEMENTS = 3276800,
    LIE_HC_UP_PANEL_BYTES = 6553600
};

#if defined(__HIPCC__)
#define LIE_HC_UP_PANEL_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_HC_UP_PANEL_INLINE static inline
#endif

/* The native HC kernel interleaves the four physical gate streams in its
 * logical output rows. These functions accept only already-checked indices. */
LIE_HC_UP_PANEL_INLINE uint32_t lie_hc_up_panel_native_element(
    uint32_t logical_row, uint32_t k) {
    return ((logical_row % 4u) * 2560u + logical_row / 4u) * 320u + k;
}

LIE_HC_UP_PANEL_INLINE uint32_t lie_hc_up_panel_packed_element(
    uint32_t logical_row, uint32_t k) {
    const uint32_t panel = (logical_row / 256u) * 10u + k / 32u;
    return panel * 8192u + (logical_row % 256u) * 32u + k % 32u;
}

/* Refusal preserves both scalar outputs. No support for another model,
 * shape or tail is inferred from this fixed coordinate contract. */
LIE_HC_UP_PANEL_INLINE int lie_hc_up_panel_coordinate(
    uint32_t logical_row, uint32_t k, uint32_t *native_element,
    uint32_t *packed_element) {
    if (logical_row >= LIE_HC_UP_PANEL_ROWS || k >= LIE_HC_UP_PANEL_K ||
        !native_element || !packed_element || native_element == packed_element)
        return 0;
    *native_element = lie_hc_up_panel_native_element(logical_row, k);
    *packed_element = lie_hc_up_panel_packed_element(logical_row, k);
    return 1;
}

#undef LIE_HC_UP_PANEL_INLINE
#endif
