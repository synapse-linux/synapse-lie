/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include "lie/gguf.h"
#include "cuda_spark_prefill_policy.h"
#include <limits.h>
#include <stdio.h>

static lie_status invalid(lie_error *e, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return LIE_INVALID;
}
static int span_valid(lie_cuda_span s, uint64_t bytes, unsigned alignment) {
    uintptr_t p = (uintptr_t)s.data;
    return p && p % alignment == 0 && bytes <= s.bytes && bytes <= SIZE_MAX &&
           bytes <= UINTPTR_MAX - p;
}
static int overlaps(lie_cuda_span a, uint64_t an, lie_cuda_span b, uint64_t bn) {
    uintptr_t x = (uintptr_t)a.data, y = (uintptr_t)b.data;
    return an && bn && (x < y ? y - x < an : x - y < bn);
}

lie_status lie_cuda_qwen4exp_scalar_mm_partial_bytes(
    uint32_t m, uint32_t n, uint32_t k, uint64_t *bytes,
    uint32_t *split_k, lie_error *e) {
    if (!m || !n || !k || m > 262140u || n > INT_MAX || k > INT_MAX ||
        !bytes || !split_k)
        return invalid(e, "Invalid Qwen4Exp native partial-scratch shape");
    uint32_t split = 1u;
    if (n >= 64u && k % 64u == 0u) {
        const uint32_t bm = m > 128u ? 128u : 16u;
        const uint64_t tiles = (((uint64_t)m + bm - 1u) / bm) *
                               (((uint64_t)n + 63u) / 64u);
        const uint32_t blocks = k / 64u;
        while (split < 32u && tiles * split < 160u &&
               blocks % (split * 2u) == 0u)
            split *= 2u;
    }
    const uint64_t elements = (uint64_t)m * n;
    if (split > 1u && elements > SIZE_MAX / (4u * split))
        return invalid(e, "Qwen4Exp native partial-scratch extent overflows");
    *bytes = split > 1u ? elements * split * 4u : 0u;
    *split_k = split;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_scalar_mm_plan(
    const lie_cuda_qwen4exp_scalar_mm_args *a,
    lie_cuda_qwen4exp_scalar_mm_sizes *out, lie_error *e) {
    if (!a || !out || a->abi_version != LIE_CUDA_QWEN4EXP_SCALAR_MM_ABI ||
        a->struct_bytes != sizeof(*a) || !a->m || !a->n || !a->k ||
        a->m > 262140u || a->n > INT_MAX || a->k > INT_MAX ||
        a->input_stride < a->k || a->input_stride > INT_MAX || a->output_f32 > 1 ||
        (a->weight_type != LIE_GGUF_F16 && a->weight_type != LIE_GGUF_F32))
        return invalid(e, "Invalid Qwen4Exp scalar matmul ABI, dimensions or source format");
    const uint64_t element_bytes = a->weight_type == LIE_GGUF_F32 ? 4u : 2u;
    const uint64_t input_elements = (uint64_t)(a->m - 1u) * a->input_stride + a->k;
    const uint64_t weight_elements = (uint64_t)a->n * a->k;
    const uint64_t output_elements = (uint64_t)a->m * a->n;
    if (input_elements > UINT64_MAX / 2u || weight_elements > UINT64_MAX / element_bytes ||
        output_elements > UINT64_MAX / (a->output_f32 ? 4u : 2u) ||
        input_elements * 2u > SIZE_MAX || weight_elements * element_bytes > SIZE_MAX ||
        output_elements * (a->output_f32 ? 4u : 2u) > SIZE_MAX)
        return invalid(e, "Qwen4Exp scalar matmul extent exceeds address space");
    uint64_t partial_bytes = 0u;
    uint32_t split_k = 1u;
    if (a->partials.data || a->partials.bytes) {
        if (!a->partials.data || !a->partials.bytes)
            return invalid(e, "Qwen4Exp native scratch requires pointer and capacity");
        lie_status status = lie_cuda_qwen4exp_scalar_mm_partial_bytes(
            a->m, a->n, a->k, &partial_bytes, &split_k, e);
        if (status != LIE_OK) return status;
    }
    const int tensorcore = a->n >= 64u && a->k % 64u == 0u;
    const uint32_t bm = tensorcore ? (a->m > 128u ? 128u : 16u) : 4u;
    const uint32_t bn = lie_spark_prefill_eligible(a->m,a->n,a->k)?128u:
        tensorcore ? 64u : 4u;
    *out = (lie_cuda_qwen4exp_scalar_mm_sizes){
        .input_bytes = input_elements * 2u,
        .weight_bytes = weight_elements * element_bytes,
        .output_bytes = output_elements * (a->output_f32 ? 4u : 2u),
        .partial_bytes = partial_bytes,
        .grid_m = (a->m + bm - 1u) / bm,
        .grid_n = (a->n + bn - 1u) / bn,
        .block_m = bm, .block_n = bn, .split_k = split_k
    };
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_scalar_mm_validate(
    const lie_cuda_qwen4exp_scalar_mm_args *a,
    lie_cuda_qwen4exp_scalar_mm_sizes *out, lie_error *e) {
    lie_cuda_qwen4exp_scalar_mm_sizes s;
    lie_status st = lie_cuda_qwen4exp_scalar_mm_plan(a, &s, e);
    if (st != LIE_OK) return st;
    const unsigned weight_alignment = a->weight_type == LIE_GGUF_F32 ? 4u : 2u;
    if (!a->stream || !span_valid(a->x, s.input_bytes, 2) ||
        !span_valid(a->weights, s.weight_bytes, weight_alignment) ||
        !span_valid(a->output, s.output_bytes, a->output_f32 ? 4u : 2u) ||
        (a->partials.data && !span_valid(a->partials, s.partial_bytes, 4u)))
        return invalid(e, "Invalid Qwen4Exp scalar matmul stream or buffer span");
    if (overlaps(a->x, s.input_bytes, a->weights, s.weight_bytes) ||
        overlaps(a->output, s.output_bytes, a->x, s.input_bytes) ||
        overlaps(a->output, s.output_bytes, a->weights, s.weight_bytes) ||
        (s.partial_bytes && (overlaps(a->partials, s.partial_bytes, a->x, s.input_bytes) ||
                            overlaps(a->partials, s.partial_bytes, a->weights, s.weight_bytes) ||
                            overlaps(a->partials, s.partial_bytes, a->output, s.output_bytes))))
        return invalid(e, "Qwen4Exp scalar matmul buffers overlap");
    *out = s;
    return LIE_OK;
}
