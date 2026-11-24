/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_SUBWAVE_PAIRS_BINDING_H
#define LIE_QUALIFY_Q8_SUBWAVE_PAIRS_BINDING_H
#include "q8-k-row-pairs-binding.h"
typedef lie_q8_k_row_pairs_binding lie_q8_subwave_pairs_binding;
typedef struct {
    uint32_t grid_x, grid_y, threads;
} lie_q8_subwave_pairs_plan;
/* Reuse the established original Q8_0/Q8_1 shape and borrowed-span validator.
 * The explicit semantic flag excludes MTP and prefill aliases. No allocation,
 * synchronization, model registration or output mutation before success. */
static inline bool lie_q8_subwave_pairs_bind(
    const lie_q8_subwave_pairs_binding *b, const lie_qwen_dense_request *r,
    bool ordinary_decode, lie_q8_subwave_pairs_plan *out) {
    lie_qwen_vector_plan native;
    if (!ordinary_decode || !out || !lie_q8_k_row_pairs_bind(b, r, &native))
        return false;
    const lie_q8_subwave_pairs_plan p = {native.grid_x, native.grid_y, 32u};
    *out = p;
    return true;
}
#ifdef __cplusplus
extern "C" {
#endif
int lie_qualify_q8_subwave_pairs(const lie_q8_subwave_pairs_binding *,
    const lie_qwen_dense_request *, bool ordinary_decode, void *stream);
#ifdef __cplusplus
}
#endif
#endif
