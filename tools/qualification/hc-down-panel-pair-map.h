/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_DOWN_PANEL_PAIR_MAP_H
#define LIE_QUALIFY_HC_DOWN_PANEL_PAIR_MAP_H
#include "lie/qwen_hc.h"

enum {
    LIE_HCD_PANEL_NATIVE = 0,
    LIE_HCD_PANEL_PAIR = 1,
    LIE_HCD_PANEL_VARIANTS = 2,
    LIE_HCD_PANEL_BM = 64,
    LIE_HCD_PANEL_BN = 32,
    LIE_HCD_PANEL_BK = 256,
    LIE_HCD_PANEL_LDS_BYTES = (64 + 32) * (256 + 8) * 2
};

/* Private qualifier only. The original C17 validator owns every span/alias
 * check. No allocation, storage copy, precision change or model admission.
 * Refusal preserves out; each grid group covers 2/2/1 native feature panels. */
static inline bool lie_hcd_panel_plan_make(
    const lie_qwen_hc_down_chain_bindings *binding, unsigned variant,
    lie_qwen_hc_down_chain_plan *out) {
    lie_qwen_hc_down_chain_plan plan;
    if (!out || variant >= LIE_HCD_PANEL_VARIANTS ||
        !lie_qwen_hc_down_fixed_surface_plan_make(binding, &plan)) return false;
    if (variant == LIE_HCD_PANEL_PAIR) plan.grid_x = 3;
    *out = plan;
    return true;
}

/* A panel origin is a feature row, not a flattened token/feature offset. */
static inline bool lie_hcd_panel_origin(unsigned group, unsigned panel,
                                       unsigned *out) {
    if (!out || group >= 3 || panel >= (group == 2 ? 1u : 2u)) return false;
    *out = group * (2u * LIE_HCD_PANEL_BM) + panel * LIE_HCD_PANEL_BM;
    return true;
}
#endif
