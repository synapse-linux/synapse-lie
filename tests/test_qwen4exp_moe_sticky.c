/* SPDX-License-Identifier: MIT */
/* CPU composition contract: expert-down must preserve gate/up's sticky word. */
#include "lie/cuda_qwen4exp_moe.h"
#include <assert.h>
#include <stdint.h>

static const void *stream = (const void *)(uintptr_t)0x1000;
static const void *status = (const void *)(uintptr_t)0x2000;
static int order[8];
static uint32_t used;

static void step(int value) {
    assert(used < sizeof(order) / sizeof(order[0]));
    order[used++] = value;
}

lie_status lie_cuda_qwen4exp_moe_validate(
    const lie_cuda_qwen4exp_moe_args *a,
    lie_cuda_qwen4exp_moe_sizes *z, lie_error *e) {
    (void)e;
    assert(a && z && a->rows == 1 && a->stream == stream);
    *z = (lie_cuda_qwen4exp_moe_sizes){.status_bytes = sizeof(uint32_t)};
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_router_enqueue(
    const lie_cuda_qwen4exp_router_args *a, lie_error *e) {
    (void)e;
    assert(a && a->rows == 1 && a->hidden == 2560 && a->stream == stream);
    step(1);
    return LIE_OK;
}

lie_status lie_cuda_experts_route_enqueue(
    const lie_cuda_expert_plan *a, lie_error *e) {
    (void)a;
    (void)e;
    assert(!"single-row decode must not build a grouped route map");
    return LIE_BACKEND_FAILED;
}

lie_status lie_cuda_qwen4exp_gate_up_enqueue_views(
    const lie_cuda_qwen4exp_tensor_view *gate,
    const lie_cuda_qwen4exp_tensor_view *up,
    const lie_cuda_qwen4exp_gate_up_args *a, lie_error *e) {
    (void)e;
    assert(gate && up && a && a->status.data == status && a->stream == stream);
    step(2); /* This stage clears the MoE status word before producing faults. */
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_dense_mm_enqueue(
    const lie_cuda_qwen4exp_tensor_view *w, uint32_t rows, uint32_t stride,
    lie_cuda_span x, lie_cuda_span out, uint32_t output_f32, void *q,
    lie_error *e) {
    (void)x;
    (void)e;
    assert(w && rows == 1 && stride >= 640 && q == stream);
    assert(output_f32 == 1 || output_f32 == 0);
    if (out.data == (void *)(uintptr_t)0x3010) step(3);
    else if (out.data == (void *)(uintptr_t)0x3020) step(4);
    else if (out.data == (void *)(uintptr_t)0x3050) step(7);
    else assert(!"unexpected dense projection destination");
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_moe_swiglu_enqueue(
    lie_cuda_span gate, lie_cuda_span up, lie_cuda_span out,
    uint32_t rows, uint32_t width, float limit, void *q, lie_error *e) {
    (void)e;
    assert(gate.data == (void *)(uintptr_t)0x3010);
    assert(up.data == (void *)(uintptr_t)0x3020);
    assert(out.data == (void *)(uintptr_t)0x3040);
    assert(rows == 1 && width == 640 && limit == 0.f && q == stream);
    step(5);
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_expert_enqueue_view_sticky(
    const lie_cuda_qwen4exp_tensor_view *w,
    const lie_cuda_qwen4exp_expert_args *a, lie_error *e) {
    (void)e;
    assert(w && a && a->status.data == status && a->stream == stream);
    assert(a->input_per_route && a->grouped_prefill == 0);
    step(6); /* Must OR down faults into the gate/up status, without clearing. */
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_moe_pack_shared_enqueue(
    lie_cuda_span shared, lie_cuda_span outputs, uint32_t rows,
    void *q, lie_error *e) {
    (void)e;
    assert(shared.data == (void *)(uintptr_t)0x3050);
    assert(outputs.data == (void *)(uintptr_t)0x3060);
    assert(rows == 1 && q == stream);
    step(8);
    return LIE_OK;
}

int main(void) {
    lie_cuda_qwen4exp_moe_args a = {
        .abi_version = LIE_CUDA_QWEN4EXP_MOE_ABI,
        .struct_bytes = sizeof(a),
        .rows = 1,
        .input_stride = 2560,
        .stream = (void *)stream,
        .gate_experts = {.encoded = {(void *)(uintptr_t)0x4010, 64}},
        .up_experts = {.encoded = {(void *)(uintptr_t)0x4020, 64}},
        .down_experts = {.encoded = {(void *)(uintptr_t)0x4030, 64}},
        .shared_gate = {.encoded = {(void *)(uintptr_t)0x4040, 64}},
        .shared_up = {.encoded = {(void *)(uintptr_t)0x4050, 64}},
        .shared_down = {.encoded = {(void *)(uintptr_t)0x4060, 64}},
        .router = {.encoded = {(void *)(uintptr_t)0x4070, 64}},
        .shared_router = {.encoded = {(void *)(uintptr_t)0x4080, 64}},
        .router_logits = {(void *)(uintptr_t)0x3000, 1},
        .shared_logit = {(void *)(uintptr_t)0x3008, 1},
        .logits = {(void *)(uintptr_t)0x3009, 1},
        .expert_ids = {(void *)(uintptr_t)0x300a, 1},
        .route_weights = {(void *)(uintptr_t)0x300b, 1},
        .routed_activations = {(void *)(uintptr_t)0x300c, 1},
        .shared_gate_logits = {(void *)(uintptr_t)0x3010, 1},
        .shared_up_logits = {(void *)(uintptr_t)0x3020, 1},
        .shared_activations = {(void *)(uintptr_t)0x3040, 1},
        .shared_down_output = {(void *)(uintptr_t)0x3050, 1},
        .expert_outputs = {(void *)(uintptr_t)0x3060, 1},
        .status = {(void *)status, sizeof(uint32_t)}
    };
    lie_error e = {0};
    assert(lie_cuda_qwen4exp_moe_enqueue(&a, &e) == LIE_OK);
    assert(used == 8);
    for (uint32_t i = 0; i < 8; ++i) assert(order[i] == (int)i + 1);
    return 0;
}
