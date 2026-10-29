/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_Q2_TILE32_GRAPH_H
#define LIE_QUALIFICATION_Q2_TILE32_GRAPH_H
#include "q2-tile32-device-map.h"
#include <string.h>

static inline bool lie_q2_tile32_graph_matrix(bool candidate,
        const lie_qwen_routed_request *r, const lie_qwen_routed_bindings *b,
        const void *const *args, size_t n, const uint32_t grid[3],
        const uint32_t block[3], size_t lds) {
    lie_qwen_routed_plan p;
    if (!r || !b || !args || n != 12 || !grid || !block || lds ||
        sizeof(void *) != 8 || sizeof(size_t) != 8) return false;
    if (candidate) {
        if (!lie_q2_tile32_plan_make(r, b, &p)) return false;
    } else if (!lie_qwen_routed_q2_down_diagnostic_eligible(r) ||
               !lie_qwen_routed_plan_make(r, &p) ||
               !lie_qwen_routed_bindings_valid(r, b)) return false;
    if (grid[0] != p.grid.x || grid[1] != p.grid.y || grid[2] != 1 ||
        block[0] != 256 || block[1] != 1 || block[2] != 1) return false;
    const uintptr_t expected[12] = {(uintptr_t)b->weights, (uintptr_t)b->input,
        (uintptr_t)b->tiles, (uintptr_t)b->bounds, (uintptr_t)b->rows_out,
        (uintptr_t)b->rows_out, 0, (uintptr_t)b->output_half, 0, r->m, r->k,
        (uintptr_t)b->inverse};
    for (unsigned i = 0; i < 12; ++i)
        if (!args[i] || memcmp(args[i], expected + i, sizeof(uintptr_t))) return false;
    return true;
}

static inline bool lie_q2_tile32_graph_map(const int32_t *bounds, int32_t *tiles,
        uint32_t *count, uint32_t expected, const void *const *args, size_t n,
        const uint32_t grid[3], const uint32_t block[3], size_t lds) {
    if (!args || n != 4 || !grid || !block || lds || sizeof(void *) != 8 ||
        !lie_q2_tile32_device_map_valid(bounds, tiles, count, expected) ||
        grid[0] != 1 || grid[1] != 1 || grid[2] != 1 ||
        block[0] != 32 || block[1] != 1 || block[2] != 1) return false;
    const void *pointers[] = {bounds, tiles, count};
    for (unsigned i = 0; i < 3; ++i)
        if (!args[i] || memcmp(args[i], pointers + i, sizeof(void *))) return false;
    return args[3] && !memcmp(args[3], &expected, sizeof(expected));
}
#endif
