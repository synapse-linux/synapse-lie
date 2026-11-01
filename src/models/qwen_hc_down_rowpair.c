/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc_down_rowpair.h"
#include <stdint.h>

bool lie_qwen_hc_down_rowpair_bind(const lie_qwen_hc_down_rowpair_binding *b,
    const lie_qwen_dense_request *r, bool ordinary,
    lie_qwen_hc_down_rowpair_plan *out) {
    if (!b || !r || !out || !ordinary || r->prefill || r->rows != 1 ||
        r->storage_type != LIE_GGUF_F16 || r->m != 320 || r->k != 10240)
        return false;
    const void *ptr[] = {b->weights, b->input, b->output};
    const size_t bytes[] = {b->weight_bytes, b->input_bytes, b->output_bytes};
    const size_t need[] = {320u * 10240u * 2u, 10240u * 4u, 320u * 4u};
    const size_t alignment[] = {2, 4, 4};
    for (unsigned i = 0; i < 3; ++i) {
        const uintptr_t at = (uintptr_t)ptr[i];
        if (!ptr[i] || bytes[i] < need[i] || at % alignment[i] ||
            bytes[i] > UINTPTR_MAX - at)
            return false;
        for (unsigned j = 0; j < i; ++j) {
            const uintptr_t other = (uintptr_t)ptr[j];
            if (!(at + bytes[i] <= other || other + bytes[j] <= at))
                return false;
        }
    }
    const lie_qwen_hc_down_rowpair_plan p = {160, 512};
    *out = p;
    return true;
}
