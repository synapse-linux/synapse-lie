/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_IQ2_FEATURE_SAME_SHAPE_GRAPH_H
#define LIE_QUALIFY_IQ2_FEATURE_SAME_SHAPE_GRAPH_H
#include "iq2-feature-wide-graph.h"
/* Both wide arms own 128 features; the unchanged tail owns 64. Validate
 * the original twelve arguments, borrowed pointers and actual geometry. */
static inline bool lie_iq2_same_shape_graph_node(
    const lie_qwen_routed_request *r, const lie_qwen_routed_bindings *b,
    bool changed, void *const *arguments, size_t count,
    const uint32_t grid[3], const uint32_t block[3], size_t dynamic_lds) {
    if (!r || (r->tile_rows != 64 && r->tile_rows != 128) ||
        (changed && r->tile_rows != 128))
        return false;
    return lie_iq2_feature_graph_node(r, b, r->tile_rows == 128,
        arguments, count, grid, block, dynamic_lds);
}
#endif
