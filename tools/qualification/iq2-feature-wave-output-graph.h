/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_IQ2_FEATURE_WAVE_OUTPUT_GRAPH_H
#define LIE_QUALIFY_IQ2_FEATURE_WAVE_OUTPUT_GRAPH_H
#include "iq2-feature-wide-graph.h"
/* Both wide arms are 128-feature CTAs. The unchanged native tail has64.
 * Validate actual arguments with the original C17 graph contract; the bool
 * passed to that contract selects geometry, not a different numerical arm. */
static inline bool lie_iq2_wave_output_graph_node(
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
