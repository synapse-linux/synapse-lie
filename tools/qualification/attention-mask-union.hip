// SPDX-License-Identifier: MIT
// Qualification counters only; no writes to masks, activations, KV or model.
#include <hip/hip_runtime.h>
#include "attention-mask-union.h"

__launch_bounds__(32) __global__ void LieAttentionMaskUnionDiagnostic(
        const uint32_t *__restrict__ mask, lie_diag_attention_union_counts *counts,
        lie_diag_attention_union_plan plan) {
    const uint32_t group = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (group >= plan.groups) return;
    uint32_t totals[LIE_DIAG_UNION_COUNTS] = {};
    lie_diag_attention_union_range ranges[LIE_DIAG_UNION_COUNTS];
#pragma unroll
    for (uint32_t k = 0; k < LIE_DIAG_UNION_COUNTS; ++k)
        ranges[k] = lie_diag_attention_union_range_make(plan, group, k);
    const uint32_t words = (ranges[6].n_blocks + 31u) / 32u;
    for (uint32_t word = lane; word < words; word += 32u) {
        uint32_t row_bits[4] = {};
#pragma unroll
        for (uint32_t q = 0; q < 4; ++q) {
            const uint32_t row = group * 4u + q;
            if (row < plan.rows)
                row_bits[q] = mask[(size_t)row * plan.mask_words + word];
        }
#pragma unroll
        for (uint32_t k = 0; k < LIE_DIAG_UNION_COUNTS; ++k) {
            const auto r = ranges[k];
            uint32_t bits = 0;
#pragma unroll
            for (uint32_t q = 0; q < 4; ++q)
                if (q < r.live_rows) bits |= row_bits[r.first_row - group * 4u + q];
            if (r.live_rows)
                totals[k] += __popc(lie_diag_attention_union_word(bits, word, r.tail_block, r.n_blocks));
        }
    }
#pragma unroll
    for (uint32_t offset = 16; offset; offset >>= 1u)
#pragma unroll
        for (uint32_t k = 0; k < LIE_DIAG_UNION_COUNTS; ++k)
            totals[k] += __shfl_xor(totals[k], offset, 32);
    if (lane == 0)
#pragma unroll
        for (uint32_t k = 0; k < LIE_DIAG_UNION_COUNTS; ++k) counts[group].blocks[k] = totals[k];
}

extern "C" int lie_diag_attention_union_submit(const lie_diag_attention_union_view *view,
        lie_diag_attention_union_counts *out, size_t bytes, void *stream) {
    lie_diag_attention_union_plan plan{};
    if (!lie_diag_attention_union_plan_make(view, out, bytes, &plan)) return -1;
    LieAttentionMaskUnionDiagnostic<<<plan.groups, 32, 0, static_cast<hipStream_t>(stream)>>>(
        view->mask, out, plan);
    return 0;
}
