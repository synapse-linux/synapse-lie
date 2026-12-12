/* SPDX-License-Identifier: MIT */
#include "cuda_qwen4exp_q4_experts_internal.h"
#include "cuda_qwen4exp_moe_profile_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>

static lie_status clear_status(const lie_cuda_qwen4exp_q4_experts_args *a, lie_error *e) {
    lie_cuda_qwen4exp_q4_experts_sizes z;
    lie_status s = lie_cuda_qwen4exp_q4_experts_validate(a, &z, e);
    if (s != LIE_OK) return s;
    cudaError_t c = cudaMemsetAsync(a->status.data, 0, z.status_bytes, (cudaStream_t)a->stream);
    if (c != cudaSuccess) {
        if (e) snprintf(e->message, sizeof(e->message),
            "CUDA Q4 expert status clear failed (%s). Drain the queue.", cudaGetErrorString(c));
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}

static bool aligned_gate_up(const lie_cuda_qwen4exp_q4_experts_args *a) {
    const uintptr_t bases = (uintptr_t)a->gate.encoded.data | (uintptr_t)a->up.encoded.data;
    return (bases & 15u) == 0;
}

lie_status lie_cuda_qwen4exp_q4_experts_enqueue(const lie_cuda_qwen4exp_q4_experts_args *a, lie_error *e) {
    lie_status s = clear_status(a, e);
    if (s != LIE_OK) return s;
    const bool words = a->output_f32 && a->rows >= 2 && a->rows <= 8 && aligned_gate_up(a) &&
        lie_kernel_variant_enabled(true, getenv("LIE_DIAG_SPARK_Q4_COHORT_GATE_WORDS"));
    s = lie_cuda_qwen4exp_q4_gate_up_kernel(a, words, e);
    if (s != LIE_OK) return s;
    return lie_cuda_qwen4exp_q4_down_kernel(a, e);
}

lie_status lie_cuda_qwen4exp_q4_experts_enqueue_decode_c1(
    const lie_cuda_qwen4exp_q4_experts_args *a, lie_error *e) {
    if (!a || a->rows != 1 || a->output_f32 != 1) return LIE_INVALID;
    const lie_status s = clear_status(a, e);
    return s == LIE_OK ? lie_cuda_qwen4exp_q4_decode_c1_kernels(a, e) : s;
}

lie_status lie_cuda_qwen4exp_q4_experts_enqueue_grouped(const lie_cuda_qwen4exp_q4_experts_args *a,
    const lie_cuda_expert_plan *plan, uint32_t max_items, lie_error *e) {
    lie_status s = clear_status(a, e);
    if (s != LIE_OK) return s;
    /* The optional tail uses the same paired scalar arithmetic and route layout. */
    const bool paired_rows = !a->output_f32 && plan->prefill &&
        lie_qwen4exp_moe_q4_grouped_rows(a->rows);
    const bool paired_gate_up = paired_rows &&
        plan->route_tile == LIE_CUDA_EXPERT_Q4_ROUTE_TILE &&
        lie_kernel_variant_enabled(true, getenv("LIE_DIAG_SPARK_Q4_GROUPED_GATE_UP_TWO_OUTPUTS"));
    lie_cuda_q4_gate_up_variant gate_up = LIE_CUDA_Q4_GATE_UP_SINGLE;
    if (paired_gate_up) {
        const bool aligned_words = aligned_gate_up(a) &&
            lie_kernel_variant_enabled(true, getenv("LIE_DIAG_SPARK_Q4_GATE_UP_WORDS"));
        gate_up = aligned_words ? LIE_CUDA_Q4_GATE_UP_PAIRED_WORDS : LIE_CUDA_Q4_GATE_UP_PAIRED;
    }
    s = lie_cuda_qwen4exp_q4_gate_up_grouped_kernel(a, plan, max_items, gate_up, e);
    if (s != LIE_OK) return s;
    lie_cuda_q4_down_variant down = LIE_CUDA_Q4_DOWN_SINGLE;
    if (paired_rows) {
        const bool standard_routes = plan->route_tile == LIE_CUDA_EXPERT_Q4_ROUTE_TILE;
        if (a->rows == 2048u && standard_routes &&
            lie_kernel_variant_enabled(false, getenv("LIE_DIAG_SPARK_Q4_DOWN_MMA")))
            down = LIE_CUDA_Q4_DOWN_MMA;
        else if (lie_kernel_variant_enabled(standard_routes, getenv("LIE_DIAG_SPARK_Q4_GROUPED_DOWN_TWO_OUTPUTS")))
            down = LIE_CUDA_Q4_DOWN_PAIRED;
    }
    return lie_cuda_qwen4exp_q4_down_grouped_kernel(a, plan, max_items, down, e);
}
