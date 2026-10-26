/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Gufo contributors; Synapse diagnostic adaptations.
 * Native union-mask rules: kernels/hip/qwen_flash/attention.hpp. */
#ifndef LIE_DIAG_ATTENTION_MASK_UNION_H
#define LIE_DIAG_ATTENTION_MASK_UNION_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __HIPCC__
#define LIE_UNION_HD __host__ __device__
#else
#define LIE_UNION_HD
#endif

/* Qualification only. These integer counters are not attention outputs,
 * timing, residency or a model-quality gate. No production linkage. */
enum { LIE_DIAG_UNION_COUNTS = 7 };
typedef struct {
    const uint32_t *mask;
    size_t mask_bytes;
    uint32_t rows, start_pos, mask_words;
} lie_diag_attention_union_view;
typedef struct {
    uint32_t blocks[LIE_DIAG_UNION_COUNTS]; /* four singles, two pairs, one quad */
} lie_diag_attention_union_counts;
typedef struct {
    uint32_t rows, start_pos, mask_words, groups;
    size_t output_bytes;
} lie_diag_attention_union_plan;
typedef struct {
    uint32_t first_row, live_rows, tail_block, n_blocks;
} lie_diag_attention_union_range;

/* Exact native sparse-WMMA row-group bounds. A zero live_rows range is empty.
 * The caller supplies a validated plan and an index below plan.groups. */
LIE_UNION_HD static inline lie_diag_attention_union_range
lie_diag_attention_union_range_make(lie_diag_attention_union_plan p,
                                   uint32_t group, uint32_t which) {
    lie_diag_attention_union_range r = {0, 0, 0, 0};
    const uint32_t width = which < 4 ? 1u : which < 6 ? 2u : 4u;
    const uint32_t offset = which < 4 ? which : which < 6 ? 2u * (which - 4u) : 0u;
    const uint32_t first = group * 4u + offset;
    if (which >= 7 || first >= p.rows) return r;
    r.first_row = first;
    r.live_rows = p.rows - first < width ? p.rows - first : width;
    const uint32_t visible_end = p.start_pos + first + r.live_rows;
    r.tail_block = (p.start_pos + first + 1u) / 4u;
    r.n_blocks = (visible_end + 3u) / 4u;
    return r;
}

/* Match union-mask tail insertion and visibility clipping without shift-by-32.
 * uint64_t word coordinates also make malformed large word indices harmless. */
LIE_UNION_HD static inline uint32_t
lie_diag_attention_union_word(uint32_t bits, uint32_t word,
                              uint32_t tail, uint32_t n_blocks) {
    const uint64_t first = (uint64_t)word * 32u;
    if (first >= n_blocks) return 0;
    if (first >= tail) bits = UINT32_MAX;
    else if (first + 32u > tail) bits |= UINT32_MAX << (tail % 32u);
    if (first + 32u > n_blocks) bits &= (UINT32_C(1) << (n_blocks % 32u)) - 1u;
    return bits;
}

#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed read-only masks and separate writable count storage. Refusal does
 * not change the plan. The diagnostic is bounded to the existing256K geometry. */
bool lie_diag_attention_union_plan_make(const lie_diag_attention_union_view *,
        lie_diag_attention_union_counts *, size_t, lie_diag_attention_union_plan *);
/* Returns enqueue status only. No allocation, wait or model execution. */
int lie_diag_attention_union_submit(const lie_diag_attention_union_view *,
        lie_diag_attention_union_counts *, size_t, void *stream);
#ifdef __cplusplus
}
#endif
#undef LIE_UNION_HD
#endif
