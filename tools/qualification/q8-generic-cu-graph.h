/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_GENERIC_CU_GRAPH_H
#define LIE_QUALIFY_Q8_GENERIC_CU_GRAPH_H
#include "q8-k-row-pairs-binding.h"
#include "lie/qwen_q8_planar.h"

/* Qualification-only, original AoS Q8_0/Q8_1/F32 spans. Reuse the bounded
 * pointer/span predicates; the cooperative kernel's shape is not inherited. */
typedef lie_q8_k_row_pairs_binding lie_q8_generic_cu_binding;

static inline bool lie_q8_generic_size_product(size_t a, size_t b, size_t *out) {
    if (b && a > SIZE_MAX / b) return false;
    *out = a * b;
    return true;
}

static inline bool lie_q8_generic_cu_bind(const lie_q8_generic_cu_binding *b,
    const lie_qwen_dense_request *r, bool ordinary_decode,
    lie_qwen_vector_plan *out) {
    lie_qwen_vector_plan p;
    lie_qwen_q8_planar_plan planar;
    if (!b || !r || !out || !ordinary_decode || r->prefill ||
        r->storage_type != LIE_GGUF_Q8_0 || r->rows != 1 ||
        !lie_qwen_vector_native_plan_make(r->rows, r->m, r->k, false, &p) ||
        p.route != LIE_QWEN_VECTOR_SINGLE || p.threads != 32 ||
        p.grid_x != r->m || p.grid_y != 1 ||
        lie_qwen_vector_k_cooperative_eligible(r, ordinary_decode) ||
        (lie_qwen_q8_planar_plan_make(r->m, r->k, SIZE_MAX, &planar) &&
         lie_qwen_q8_planar_vocabulary_eligible(r, &planar))) return false;
    size_t blocks, weight_bytes, input_bytes, output_bytes;
    if (!lie_q8_generic_size_product(r->m, r->k / 32u, &blocks) ||
        !lie_q8_generic_size_product(blocks, 34u, &weight_bytes) ||
        !lie_q8_generic_size_product(p.input_stride, 36u, &input_bytes) ||
        !lie_q8_generic_size_product(r->m, sizeof(float), &output_bytes) ||
        b->weight_bytes < weight_bytes ||
        b->input_bytes < input_bytes ||
        b->output_bytes < output_bytes ||
        !lie_q8_k_rows_span(b->weights, b->weight_bytes, 2) ||
        !lie_q8_k_rows_span(b->input, b->input_bytes, 4) ||
        !lie_q8_k_rows_span(b->output, b->output_bytes, 4) ||
        !lie_q8_k_rows_disjoint(b->weights, b->weight_bytes, b->input, b->input_bytes) ||
        !lie_q8_k_rows_disjoint(b->weights, b->weight_bytes, b->output, b->output_bytes) ||
        !lie_q8_k_rows_disjoint(b->input, b->input_bytes, b->output, b->output_bytes))
        return false;
    *out = p;
    return true;
}

static inline bool lie_q8_generic_cu_graph_node(const lie_q8_generic_cu_binding *b,
    const lie_qwen_dense_request *r, bool ordinary_decode, unsigned arm,
    void *const *arguments, size_t count, const uint32_t grid[3],
    const uint32_t block[3], size_t dynamic_lds) {
    lie_qwen_vector_plan p;
    if (arm > 1 || !arguments || count != 8 || !grid || !block || dynamic_lds ||
        !lie_q8_generic_cu_bind(b, r, ordinary_decode, &p) ||
        grid[0] != p.grid_x || grid[1] != p.grid_y || grid[2] != 1 ||
        block[0] != p.threads || block[1] != 1 || block[2] != 1) return false;
    const uintptr_t pointers[] = {(uintptr_t)b->weights, 0,
                                 (uintptr_t)b->input, (uintptr_t)b->output};
    const uint32_t integers[] = {r->k, r->m, p.input_stride, 1};
    for (size_t i = 0; i < 8; ++i) {
        if (!arguments[i]) return false;
        if (i < 4) {
            uintptr_t value;
            memcpy(&value, arguments[i], sizeof value);
            if (value != pointers[i]) return false;
        } else {
            uint32_t value;
            memcpy(&value, arguments[i], sizeof value);
            if (value != integers[i - 4]) return false;
        }
    }
    return true;
}
#endif
