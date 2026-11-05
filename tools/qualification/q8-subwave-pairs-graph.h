/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_SUBWAVE_PAIRS_GRAPH_H
#define LIE_QUALIFY_Q8_SUBWAVE_PAIRS_GRAPH_H
#include "q8-subwave-pairs-binding.h"
static inline bool lie_q8_subwave_pairs_graph_node(
    const lie_q8_subwave_pairs_binding *b, const lie_qwen_dense_request *r,
    unsigned arm, void *const *arguments, size_t count,
    const uint32_t grid[3], const uint32_t block[3], size_t dynamic_lds) {
    lie_q8_subwave_pairs_plan p;
    if (arm > 1 || !arguments || count != 3 || !grid || !block || dynamic_lds ||
        !lie_q8_subwave_pairs_bind(b, r, true, &p) ||
        grid[0] != (arm ? p.grid_x : r->m) || grid[1] != 1 || grid[2] != 1 ||
        block[0] != (arm ? 32u : 64u) || block[1] != 1 || block[2] != 1)
        return false;
    const uintptr_t expected[3] = {(uintptr_t)b->weights, (uintptr_t)b->input, (uintptr_t)b->output};
    for (size_t i = 0; i < 3; ++i) {
        uintptr_t actual;
        if (!arguments[i]) return false;
        memcpy(&actual, arguments[i], sizeof actual);
        if (actual != expected[i]) return false;
    }
    return true;
}
#endif
