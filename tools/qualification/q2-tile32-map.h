/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_Q2_TILE32_MAP_H
#define LIE_QUALIFICATION_Q2_TILE32_MAP_H
#include "lie/qwen_routed.h"
#include <stdint.h>

/* Private width qualification. Borrow the existing compact bounds and row
 * permutation; only descriptor stride changes. No allocation or GPU access. */
enum { LIE_Q2_T32_EXPERTS = 512, LIE_Q2_T32_MAX_ROWS = 28160,
       LIE_Q2_T32_MAX_TILES = 32768 };

static inline bool lie_q2_t32_span(const void *p, size_t bytes,
                                  uintptr_t *begin, uintptr_t *end) {
    const uintptr_t at = (uintptr_t)p;
    if (!p || !bytes || at > UINTPTR_MAX - bytes) return false;
    *begin = at; *end = at + bytes;
    return true;
}

static inline bool lie_q2_t32_disjoint(const void *a, size_t an,
                                      const void *b, size_t bn) {
    uintptr_t ab, ae, bb, be;
    return lie_q2_t32_span(a, an, &ab, &ae) &&
           lie_q2_t32_span(b, bn, &bb, &be) && (ae <= bb || be <= ab);
}

/* Refusal preserves both output spans, including the returned count. Validate
 * every bound and capacity before publishing any descriptor. */
static inline bool lie_q2_tile32_map_make(const int32_t *bounds, size_t n_bounds,
                                         int32_t *map, size_t capacity,
                                         uint32_t *count) {
    if (!bounds || !map || !count || n_bounds != LIE_Q2_T32_EXPERTS + 1 ||
        !capacity || capacity > LIE_Q2_T32_MAX_TILES ||
        (uintptr_t)bounds % sizeof(int32_t) ||
        (uintptr_t)map % sizeof(int32_t) || (uintptr_t)count % sizeof(uint32_t) ||
        !lie_q2_t32_disjoint(bounds, n_bounds * sizeof(*bounds),
                             map, capacity * sizeof(*map)) ||
        !lie_q2_t32_disjoint(count, sizeof(*count), bounds, n_bounds * sizeof(*bounds)) ||
        !lie_q2_t32_disjoint(count, sizeof(*count), map, capacity * sizeof(*map)))
        return false;
    if (bounds[0] != 0) return false;
    uint32_t required = 0;
    for (unsigned e = 0; e < LIE_Q2_T32_EXPERTS; ++e) {
        if (bounds[e] < 0 || bounds[e + 1] < bounds[e] ||
            bounds[e + 1] > LIE_Q2_T32_MAX_ROWS) return false;
        const uint32_t rows = (uint32_t)(bounds[e + 1] - bounds[e]);
        if (rows > 2048 || rows % 16) return false;
        required += (rows + 31u) / 32u;
    }
    if (required > capacity) return false;
    uint32_t at = 0;
    for (unsigned e = 0; e < LIE_Q2_T32_EXPERTS; ++e) {
        const uint32_t rows = (uint32_t)(bounds[e + 1] - bounds[e]);
        for (uint32_t tile = 0; tile < (rows + 31u) / 32u; ++tile)
            map[at++] = (int32_t)(e | (tile << 16));
    }
    *count = required;
    return true;
}

static inline bool lie_q2_tile32_plan_make(const lie_qwen_routed_request *r,
                                          const lie_qwen_routed_bindings *b,
                                          lie_qwen_routed_plan *out) {
    if (!r || !b || !out || r->tile_rows != 32 ||
        r->operation != LIE_QWEN_ROUTED_Q2_SCALED_HALF || r->storage_type != 10 ||
        r->m != 2560 || r->k != 640 || !r->tiles ||
        r->tiles > LIE_Q2_T32_MAX_TILES || r->packed ||
        b->up || b->swiglu_gate || b->output || b->rows_in != b->rows_out)
        return false;
    /* Reuse the authoritative storage/shape/binding contract. This does not
     * add BN32 to production eligibility: only the private plan changes width. */
    lie_qwen_routed_request parent = *r;
    parent.tile_rows = 48;
    lie_qwen_routed_plan plan;
    if (!lie_qwen_routed_q2_down_diagnostic_eligible(&parent) ||
        !lie_qwen_routed_plan_make(&parent, &plan) ||
        !lie_qwen_routed_bindings_valid(&parent, b) ||
        (uintptr_t)b->weights % 4 || (uintptr_t)b->input % 16 ||
        (uintptr_t)b->tiles % 4 || (uintptr_t)b->bounds % 4 ||
        (uintptr_t)b->rows_out % 4 || (uintptr_t)b->inverse % 4 ||
        (uintptr_t)b->output_half % 16)
        return false;
    plan.tile_rows = 32;
    *out = plan;
    return true;
}
#endif
