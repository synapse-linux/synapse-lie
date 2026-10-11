/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include "lie/gguf.h"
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
    *out = (lie_cuda_qwen4exp_scalar_mm_sizes){
        .input_bytes = input_elements * 2u,
        .weight_bytes = weight_elements * element_bytes,
        .output_bytes = output_elements * (a->output_f32 ? 4u : 2u),
        .grid_m = (a->m + 3u) / 4u,
        .grid_n = (a->n + 3u) / 4u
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
        !span_valid(a->output, s.output_bytes, a->output_f32 ? 4u : 2u))
        return invalid(e, "Invalid Qwen4Exp scalar matmul stream or buffer span");
    if (overlaps(a->x, s.input_bytes, a->weights, s.weight_bytes) ||
        overlaps(a->output, s.output_bytes, a->x, s.input_bytes) ||
        overlaps(a->output, s.output_bytes, a->weights, s.weight_bytes))
        return invalid(e, "Qwen4Exp scalar matmul buffers overlap");
    *out = s;
    return LIE_OK;
}
