/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_DOWN_PANEL_PAIR_GRAPH_H
#define LIE_QUALIFY_HC_DOWN_PANEL_PAIR_GRAPH_H
#include "hc-down-panel-pair-map.h"
#include "hc-down-fixed-surface-graph.h"

/* Match the actual paired/native grid before reusing the original four-pointer
 * ABI reader. Function identity is checked first by hc_graph_check(). */
static inline bool lie_hcd_panel_graph_node(
    const lie_qwen_hc_down_chain_bindings *binding, void *const *args, size_t count,
    const uint32_t grid[3], const uint32_t block[3], size_t lds, unsigned arm) {
    lie_qwen_hc_down_chain_plan plan;
    if (!grid || !lie_hcd_panel_plan_make(binding, arm, &plan) ||
        grid[0] != plan.grid_x || grid[1] != plan.grid_y || grid[2] != 1) return false;
    const uint32_t native_grid[3] = {5, 64, 1};
    return lie_hc_fixed_graph_node(binding, args, count, native_grid, block, lds, 1);
}
#endif
