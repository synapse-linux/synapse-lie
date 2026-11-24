/* SPDX-License-Identifier: MIT */
#include "attention-mask-union.h"

bool lie_diag_attention_union_plan_make(const lie_diag_attention_union_view *v,
        lie_diag_attention_union_counts *counts, size_t bytes,
        lie_diag_attention_union_plan *out) {
    if (!v || !out || !v->mask || !counts || !v->rows || v->rows > 2048 ||
        v->start_pos > 262144 || v->rows > 262144 - v->start_pos ||
        !v->mask_words || v->mask_words > 2050 ||
        ((uintptr_t)v->mask % _Alignof(uint32_t)) ||
        ((uintptr_t)counts % _Alignof(lie_diag_attention_union_counts))) return false;
    const uint64_t blocks = ((uint64_t)v->start_pos + v->rows + 3u) / 4u;
    if (v->mask_words < (blocks + 31u) / 32u) return false;
    const uint64_t mask_bytes = (uint64_t)v->rows * v->mask_words * sizeof(uint32_t);
    const uint32_t groups = (v->rows + 3u) / 4u;
    const size_t needed = (size_t)groups * sizeof(*counts);
    if (mask_bytes > SIZE_MAX || v->mask_bytes < mask_bytes || bytes < needed ||
        (uintptr_t)v->mask > UINTPTR_MAX - (size_t)mask_bytes ||
        (uintptr_t)counts > UINTPTR_MAX - needed) return false;
    const uintptr_t m = (uintptr_t)v->mask, c = (uintptr_t)counts;
    if (m < c + needed && c < m + (size_t)mask_bytes) return false;
    const uintptr_t o = (uintptr_t)out, input = (uintptr_t)v;
    if (o % _Alignof(lie_diag_attention_union_plan) ||
        o > UINTPTR_MAX - sizeof(*out) || input > UINTPTR_MAX - sizeof(*v) ||
        (o < m + (size_t)mask_bytes && m < o + sizeof(*out)) ||
        (o < c + needed && c < o + sizeof(*out)) ||
        (o < input + sizeof(*v) && input < o + sizeof(*out))) return false;
    lie_diag_attention_union_plan p = {v->rows, v->start_pos, v->mask_words, groups, needed};
    *out = p;
    return true;
}
