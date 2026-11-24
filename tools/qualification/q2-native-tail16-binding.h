/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q2_NATIVE_TAIL16_BINDING_H
#define LIE_QUALIFY_Q2_NATIVE_TAIL16_BINDING_H
#include "lie/qwen_routed.h"
#include <string.h>

/* Private qualifier only. The HIP runtime owns the host argument-value array;
 * device addresses are compared, never dereferenced. The original scaled-half
 * ABI writes F16 through its float-output argument and consumes rows_out twice.
 */
static inline bool lie_q2_tail16_graph_node(const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b, const void *const *args, size_t count,
    const uint32_t grid[3], const uint32_t block[3], size_t lds) {
    lie_qwen_routed_plan p;
    if (!r || !b || !args || count != 12 || !grid || !block || lds ||
        sizeof(void *) != 8 || sizeof(size_t) != 8 ||
        r->operation != LIE_QWEN_ROUTED_Q2_SCALED_HALF || r->m != 2560 ||
        (r->tile_rows != 16 && r->tile_rows != 48) ||
        !lie_qwen_routed_plan_make(r, &p) || !lie_qwen_routed_bindings_valid(r, b) ||
        grid[0] != p.grid.x || grid[1] != p.grid.y || grid[2] != 1 ||
        block[0] != 256 || block[1] != 1 || block[2] != 1)
        return false;
    const void *expected[] = {b->weights, b->input, b->tiles, b->bounds,
        b->rows_out, b->rows_out, NULL, b->output_half, NULL, b->inverse};
    for (size_t i = 0; i < 12; ++i) {
        if (!args[i]) return false;
        if (i == 9 || i == 10) {
            const size_t scalar = i == 9 ? r->m : r->k;
            if (memcmp(args[i], &scalar, sizeof(scalar))) return false;
        } else {
            const size_t at = i == 11 ? 9 : i;
            if (memcmp(args[i], expected + at, sizeof(void *))) return false;
        }
    }
    return true;
}

/* Bijection over routed slots for the explicitly synthetic second layout.
 * Actual down input and output use the same slot map. Original prompt-token
 * gather indices from the IQ2 gate/up fixture are not Q2 down input indices. */
static inline uint32_t lie_q2_tail16_slot(uint32_t original, uint32_t slots,
                                         unsigned mode) {
    if (!slots || original >= slots || mode > 1 || (mode && slots != 20480u))
        return UINT32_MAX;
    return mode ? (uint32_t)(((uint64_t)original * 37u + 17u) % slots) : original;
}
#endif
