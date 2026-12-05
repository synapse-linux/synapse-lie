/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_q4_experts.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
static lie_status invalid(lie_error *e, const char *s) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", s);
    return LIE_INVALID;
}
/* The owner exposes its dense FP8 budget on every tensor view. The Q4
 * kernels borrow only the encoded expert spans and never stage dense FP8. */
static int original(const lie_cuda_qwen4exp_tensor_view *v, uint32_t type, uint32_t k, uint32_t n) {
    if (v->type != type || v->rank != 3 || v->dimensions[0] != k ||
        v->dimensions[1] != n || v->dimensions[2] != 512 || v->packed_only ||
        v->hc_q8_phase_mask || v->hc_q8.data || v->hc_q8.bytes ||
        v->packed_q8_codes.data || v->packed_q8_codes.bytes || v->packed_q8_scales.data ||
        v->packed_q8_scales.bytes || v->packed_joint_q8_codes.data || v->packed_joint_q8_codes.bytes ||
        v->packed_joint_q8_scales.data || v->packed_joint_q8_scales.bytes || v->packed_joint_q8_columns) return 0;
    for (uint32_t i = 3; i < LIE_GGUF_RANK_LIMIT; ++i) if (v->dimensions[i]) return 0;
    return 1;
}
lie_status lie_cuda_qwen4exp_q4_experts_plan(const lie_cuda_qwen4exp_q4_experts_args *a,
    lie_cuda_qwen4exp_q4_experts_sizes *out, lie_error *e) {
    if (!a || !out || a->abi_version != LIE_CUDA_QWEN4EXP_Q4_EXPERTS_ABI ||
        a->struct_bytes != sizeof(*a) || !a->rows || a->rows > 2048 ||
        a->input_stride < 2560 || a->input_stride > INT_MAX || a->output_f32 > 1 ||
        !isfinite(a->swiglu_limit) || a->swiglu_limit < 0.f)
        return invalid(e, "Invalid original Q4 expert ABI, rows, stride, output or clipping limit");
    if (!original(&a->gate, LIE_GGUF_Q4_K, 2560, 640) ||
        !original(&a->up, LIE_GGUF_Q4_K, 2560, 640) ||
        !original(&a->down, LIE_GGUF_MXFP4, 640, 2560))
        return invalid(e, "Original Q4 experts require Q4_K gate/up and unpadded MXFP4 down");
    *out = (lie_cuda_qwen4exp_q4_experts_sizes){
        .input_bytes = ((uint64_t)(a->rows - 1) * a->input_stride + 2560) * 2,
        .gate_bytes = UINT64_C(512) * 640 * (2560 / 256) * 144,
        .up_bytes = UINT64_C(512) * 640 * (2560 / 256) * 144,
        .down_bytes = UINT64_C(512) * 2560 * (640 / 32) * 17,
        .id_bytes = (uint64_t)a->rows * 11 * 4,
        .activation_bytes = (uint64_t)a->rows * 11 * 640 * 2,
        .output_bytes = (uint64_t)a->rows * 11 * 2560 * (a->output_f32 ? 4 : 2),
        .status_bytes = 4, .gate_blocks = 640 / 4, .down_blocks = 2560 / 4, .slots = 11};
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_q4_experts_validate(const lie_cuda_qwen4exp_q4_experts_args *a,
    lie_cuda_qwen4exp_q4_experts_sizes *out, lie_error *e) {
    lie_cuda_qwen4exp_q4_experts_sizes z;
    lie_status s = lie_cuda_qwen4exp_q4_experts_plan(a, &z, e); if (s != LIE_OK) return s;
    if (!out || !a->stream) return invalid(e, "Missing original Q4 expert queue or size output");
    const lie_cuda_span spans[] = {a->x, a->gate.encoded, a->up.encoded, a->down.encoded,
        a->expert_ids, a->activations, a->output, a->status, a->upstream_status};
    const uint64_t bytes[] = {z.input_bytes, z.gate_bytes, z.up_bytes, z.down_bytes, z.id_bytes,
        z.activation_bytes, z.output_bytes, 4, a->upstream_status.data ? 4u : 0u};
    const unsigned alignment[] = {2, 2, 2, 1, 4, 2, a->output_f32 ? 4u : 2u, 4, 4};
    for (size_t i = 0; i < sizeof(spans)/sizeof(*spans); ++i) {
        uintptr_t p = (uintptr_t)spans[i].data;
        if (!bytes[i]) {
            if (p || spans[i].bytes) return invalid(e, "Unused Q4 expert upstream guard must be empty");
            continue;
        }
        if (!p || p % alignment[i] || bytes[i] > spans[i].bytes || bytes[i] > SIZE_MAX || bytes[i] > UINTPTR_MAX - p)
            return invalid(e, "Invalid original Q4 expert span");
        for (size_t j = 0; j < i; ++j) {
            uintptr_t q = (uintptr_t)spans[j].data;
            if (bytes[j] && (p < q ? q - p < bytes[i] : p - q < bytes[j]))
                return invalid(e, "Original Q4 expert spans overlap");
        }
    }
    *out = z; return LIE_OK;
}
