/* SPDX-License-Identifier: MIT */
/* CPU composition contract for decode and grouped-prefill MoE dispatch. */
#include "lie/cuda_qwen4exp_moe.h"
#include "lie/cuda_qwen4exp_q4_experts.h"
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

static const void *stream = (const void *)(uintptr_t)0x1000;
static const void *status = (const void *)(uintptr_t)0x2000;
static int order[10];
static uint32_t used;
static uint32_t expected_rows=1u,expected_grouped,expected_decode,expected_fused,
    expected_packed,expected_kind,expected_q4,expected_q4_output_f32;
static uint32_t expected_q4_tile = 16u, expected_q4_items = 1921u;
static uint32_t expected_q4_shared_prefill;
#define HAS_ROUTE (expected_grouped||expected_decode)

static void step(int value) {
    assert(used < sizeof(order) / sizeof(order[0]));
    order[used++] = value;
}

lie_status lie_cuda_qwen4exp_moe_validate(
    const lie_cuda_qwen4exp_moe_args *a,
    lie_cuda_qwen4exp_moe_sizes *z, lie_error *e) {
    (void)e;
    assert(a && z && a->rows == expected_rows && a->stream == stream);
    if(HAS_ROUTE)
        assert(a->route_members.data&&a->route_items.data&&a->route_counts.data);
    *z = (lie_cuda_qwen4exp_moe_sizes){.status_bytes = sizeof(uint32_t),
        .route_plan = {.pairs = HAS_ROUTE ? a->rows * 11u : 0u,
                       .max_items = HAS_ROUTE ? expected_q4_items : 0u}};
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_router_enqueue(
    const lie_cuda_qwen4exp_router_args *a, lie_error *e) {
    (void)e;
    assert(a && a->rows == expected_rows && a->hidden == 2560 && a->stream == stream);
    if (expected_q4) assert(a->mode == LIE_CUDA_QMM_DECODE);
    step(1);
    return LIE_OK;
}

static unsigned shared_gate_calls;
lie_status lie_cuda_qwen4exp_router_shared_gate_enqueue(
    const lie_cuda_qwen4exp_router_args *a, lie_error *e) {
    assert(!expected_q4 && a->rows == 2u && a->mode == LIE_CUDA_QMM_DECODE);
    ++shared_gate_calls;
    return lie_cuda_qwen4exp_router_enqueue(a, e);
}

lie_status lie_cuda_experts_route_enqueue(
    const lie_cuda_expert_plan *a, lie_error *e) {
    (void)e;
    assert(HAS_ROUTE&&a);
    assert(a->rows==expected_rows&&a->slots==11&&a->experts==513&&
        a->prefill==expected_grouped&&a->route_tile==(expected_q4 ? expected_q4_tile : 0u)&&a->stream==stream);
    assert(a->picks.data==(void *)(uintptr_t)0x300a);
    assert(a->members.data==(void *)(uintptr_t)0x3100);
    assert(a->items.data==(void *)(uintptr_t)0x3200);
    assert(a->counts.data==(void *)(uintptr_t)0x3300);
    step(2);
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_gate_up_enqueue_views(
    const lie_cuda_qwen4exp_tensor_view *gate,
    const lie_cuda_qwen4exp_tensor_view *up,
    const lie_cuda_qwen4exp_gate_up_args *a, lie_error *e) {
    (void)e;
    assert(!expected_q4 && gate && up && a && a->status.data == status && a->stream == stream);
    assert(a->rows==expected_rows&&a->grouped_prefill==expected_grouped);
    if(HAS_ROUTE)assert(a->route_plan.rows==expected_rows&&
        a->route_plan.route_tile==0&&a->route_plan.picks.data==a->expert_ids.data);
    assert(a->grouped_decode==expected_decode);
    if(expected_decode)assert(a->decode_launch.gate_up_blocks==2u);
    assert(a->shared_gate_weights.data==(expected_fused?(void *)(uintptr_t)0x4040:NULL));
    assert(a->shared_up_weights.data==(expected_fused?(void *)(uintptr_t)0x4050:NULL));
    assert(a->packed_gate_up_kind==expected_kind);
    assert(a->packed_gate_up.data==(expected_packed?(void *)(uintptr_t)0x5000:NULL));
    step(HAS_ROUTE?3:2); /* Clear status before producing faults. */
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_dense_mm_enqueue(
    const lie_cuda_qwen4exp_tensor_view *w, uint32_t rows, uint32_t stride,
    lie_cuda_span x, lie_cuda_span out, uint32_t output_f32, void *q,
    lie_error *e) {
    (void)x;
    (void)e;
    assert(!expected_fused && w && rows == expected_rows && stride >= 640 && q == stream);
    assert(output_f32 == 1 || output_f32 == 0);
    if (out.data == (void *)(uintptr_t)0x3010) step(HAS_ROUTE?4:3);
    else if (out.data == (void *)(uintptr_t)0x3020) step(HAS_ROUTE?5:4);
    else if (out.data == (void *)(uintptr_t)0x3050) {
        assert(output_f32 == (expected_q4 ? expected_q4_output_f32 : !expected_grouped));
        step(expected_q4 ? 6 + HAS_ROUTE : (HAS_ROUTE ? 8 : 7));
    }
    else assert(!"unexpected dense projection destination");
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t rows,uint32_t stride,
    lie_cuda_span x,lie_cuda_span out,uint32_t output_f32,void *q,
    lie_cuda_span partials,uint32_t mode,lie_error *e) {
    assert(mode==((!expected_q4&&expected_grouped)||expected_q4_shared_prefill
                   ?LIE_CUDA_QMM_PREFILL:LIE_CUDA_QMM_DECODE));
    assert(!partials.data&&!partials.bytes);
    return lie_cuda_qwen4exp_dense_mm_enqueue(w,rows,stride,x,out,
        output_f32,q,e);
}

lie_status lie_cuda_qwen4exp_moe_swiglu_enqueue(
    lie_cuda_span gate, lie_cuda_span up, lie_cuda_span out,
    uint32_t rows, uint32_t width, float limit, void *q, lie_error *e) {
    (void)e;
    assert(gate.data == (void *)(uintptr_t)0x3010);
    assert(up.data == (void *)(uintptr_t)0x3020);
    assert(out.data == (void *)(uintptr_t)0x3040);
    assert(rows == expected_rows && width == 640 && limit == 0.f && q == stream);
    step(HAS_ROUTE?6:5);
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_expert_enqueue_view_sticky(
    const lie_cuda_qwen4exp_tensor_view *w,
    const lie_cuda_qwen4exp_expert_args *a, lie_error *e) {
    (void)e;
    assert(!expected_q4 && w && a && a->status.data == status && a->stream == stream);
    assert(a->input_per_route && a->grouped_prefill == expected_grouped);
    assert(a->output_bf16==expected_grouped);
    if(HAS_ROUTE)assert(a->route_plan.rows==expected_rows&&
        a->route_plan.route_tile==0&&a->route_plan.picks.data==a->expert_ids.data);
    assert(a->grouped_decode==expected_decode);
    if(expected_decode)assert(a->decode_launch.q2_blocks==8u);
    assert(a->shared_weights.data==(expected_fused?(void *)(uintptr_t)0x4060:NULL));
    assert(a->packed_weights.data==(expected_packed?(void *)(uintptr_t)0x6000:NULL));
    step(HAS_ROUTE?7:6); /* OR down faults without clearing gate/up status. */
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_q4_experts_enqueue(
    const lie_cuda_qwen4exp_q4_experts_args *a, lie_error *e) {
    (void)e;
    assert(expected_q4 && a && a->status.data == status && a->stream == stream);
    assert(a->rows == expected_rows && a->output_f32 == expected_q4_output_f32);
    assert(a->gate.type == LIE_GGUF_Q4_K && a->up.type == LIE_GGUF_Q4_K &&
        a->down.type == LIE_GGUF_MXFP4);
    assert(a->expert_ids.data == (void *)(uintptr_t)0x300a);
    assert(a->activations.data == (void *)(uintptr_t)0x300c);
    assert(a->output.data == (void *)(uintptr_t)0x3060);
    step(2 + HAS_ROUTE);
    return LIE_OK;
}

static unsigned c1_q4_decode_calls;

lie_status lie_cuda_qwen4exp_q4_experts_enqueue_decode_c1(
    const lie_cuda_qwen4exp_q4_experts_args *a, lie_error *e) {
    assert(a->rows == 1 && a->output_f32 == 1);
    ++c1_q4_decode_calls;
    return lie_cuda_qwen4exp_q4_experts_enqueue(a, e);
}

lie_status lie_cuda_qwen4exp_q4_experts_enqueue_grouped(
    const lie_cuda_qwen4exp_q4_experts_args *a, const lie_cuda_expert_plan *plan,
    uint32_t max_items, lie_error *e) {
    assert(expected_q4 && expected_grouped && max_items == expected_q4_items);
    assert(plan->picks.data == a->expert_ids.data && plan->route_tile == expected_q4_tile);
    return lie_cuda_qwen4exp_q4_experts_enqueue(a, e);
}

lie_status lie_cuda_qwen4exp_moe_pack_shared_enqueue(
    lie_cuda_span shared, lie_cuda_span outputs, uint32_t rows,
    uint32_t output_f32, void *q, lie_error *e) {
    (void)e;
    assert(shared.data == (void *)(uintptr_t)0x3050);
    assert(outputs.data == (void *)(uintptr_t)0x3060);
    assert(rows == expected_rows && q == stream);
    assert(output_f32 == (expected_q4 ? expected_q4_output_f32 : !expected_grouped));
    step(expected_q4 ? 7 + HAS_ROUTE : (HAS_ROUTE ? 9 : 8));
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
    lie_qwen4exp_dispatch_profile profile={0};a.gate_experts.profile=&profile;
    assert(lie_cuda_qwen4exp_moe_enqueue(&a, &e) == LIE_OK);
    assert(profile.moe[LIE_CUDA_QMM_DECODE][0][0].direct==1u);
    assert(used == 8);
    for (uint32_t i = 0; i < 8; ++i) assert(order[i] == (int)i + 1);

    /* Multi-row prefill must build one route map and share it across both
     * routed projections, while preserving the same sticky status order. */
    a.gate_experts.type = a.up_experts.type = LIE_GGUF_IQ2_XXS;
    a.down_experts.type = LIE_GGUF_Q2_K;
    a.shared_router.type = LIE_GGUF_F32;
    expected_rows=2;expected_grouped=1;used=0;
    a.rows=expected_rows;a.mode=LIE_CUDA_QMM_PREFILL;
    a.route_members=(lie_cuda_span){(void *)(uintptr_t)0x3100,1024};
    a.route_items=(lie_cuda_span){(void *)(uintptr_t)0x3200,1024};
    a.route_counts=(lie_cuda_span){(void *)(uintptr_t)0x3300,12};
    assert(lie_cuda_qwen4exp_moe_enqueue(&a,&e)==LIE_OK);
    assert(used==9);
    for(uint32_t i=0;i<9;++i)assert(order[i]==(int)i+1);
    expected_grouped=0u;expected_decode=1u;used=0u;
    a.mode=LIE_CUDA_QMM_DECODE;
    a.decode_launch=(lie_cuda_qwen4exp_expert_launch){
        LIE_CUDA_QWEN4EXP_EXPERT_LAUNCH_ABI,sizeof(a.decode_launch),4u,8u,2u,3u,5u,8u,2u,3u,5u,0};
    assert(lie_cuda_qwen4exp_moe_enqueue(&a,&e)==LIE_OK);
    assert(used==9u);
    for(uint32_t i=0;i<9u;++i)assert(order[i]==(int)i+1);
    assert(shared_gate_calls == 1u);
    /* A retained launch descriptor must not change explicit prefill math. */
    expected_grouped=1u;expected_decode=0u;used=0u;a.mode=LIE_CUDA_QMM_PREFILL;
    assert(lie_cuda_qwen4exp_moe_enqueue(&a,&e)==LIE_OK);
    assert(used==9u);
    for(uint32_t i=0;i<9u;++i)assert(order[i]==(int)i+1);
    /* A fused phase has only router, optional route plan, gate/up and sticky
     * down. Shared matrices must reach those leaves; no separate FFN calls. */
    expected_fused=1u;a.shared_expert_fused=1u;
    expected_packed=1u;
    expected_kind=a.packed_gate_up_kind=LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED;
    a.packed_gate_up=(lie_cuda_span){(void *)(uintptr_t)0x5000,64u};
    a.packed_down=(lie_cuda_span){(void *)(uintptr_t)0x6000,64u};
    profile.capturing=1u;
    for(uint32_t phase=0u;phase<3u;++phase) {
        expected_grouped=phase==0u;expected_decode=phase==2u;used=0u;
        a.mode=expected_grouped?LIE_CUDA_QMM_PREFILL:LIE_CUDA_QMM_DECODE;
        if(phase==1u)a.decode_launch=(lie_cuda_qwen4exp_expert_launch){0};
        if(phase==2u)a.decode_launch=(lie_cuda_qwen4exp_expert_launch){
            LIE_CUDA_QWEN4EXP_EXPERT_LAUNCH_ABI,sizeof(a.decode_launch),4u,8u,2u,3u,5u,8u,2u,3u,5u,0};
        assert(lie_cuda_qwen4exp_moe_enqueue(&a,&e)==LIE_OK);
        assert(profile.moe[a.mode][!!HAS_ROUTE][1].captured==1u&&
            !profile.moe[a.mode][!!HAS_ROUTE][1].direct);
        assert(used==(HAS_ROUTE?4u:3u));
        assert(order[0]==1&&order[used-2u]==(HAS_ROUTE?3:2)&&order[used-1u]==(HAS_ROUTE?7:6));
    }
    assert(profile.packed_gate_up_prefill.captured==1u&&
        profile.packed_down_prefill.captured==1u);
    assert(profile.packed_gate_up_decode.captured==2u&&
        profile.packed_down_decode.captured==2u);
    assert(shared_gate_calls == 3u);
    expected_q4 = 1u;
    expected_grouped = expected_decode = expected_fused = expected_packed = expected_kind = 0u;
    a.decode_launch = (lie_cuda_qwen4exp_expert_launch){0};
    a.route_members = a.route_items = a.route_counts = (lie_cuda_span){0};
    a.shared_expert_fused = a.packed_gate_up_kind = 0u;
    a.packed_gate_up = a.packed_down = (lie_cuda_span){0};
    a.gate_experts.type = a.up_experts.type = LIE_GGUF_Q4_K;
    a.down_experts.type = LIE_GGUF_MXFP4;
    for (uint32_t mode = LIE_CUDA_QMM_DECODE; mode <= LIE_CUDA_QMM_PREFILL; ++mode) {
        a.mode = mode;
        expected_q4_output_f32 = mode == LIE_CUDA_QMM_DECODE;
        used = 0;
        assert(lie_cuda_qwen4exp_moe_enqueue(&a, &e) == LIE_OK);
        assert(used == 7u);
        for (uint32_t i = 0; i < used; ++i) assert(order[i] == (int)i + 1);
    }
    a.mode = LIE_CUDA_QMM_PREFILL;
    a.rows = expected_rows = 2048u;
    expected_grouped = 1u;
    a.route_members = (lie_cuda_span){(void *)(uintptr_t)0x3100, 1};
    a.route_items = (lie_cuda_span){(void *)(uintptr_t)0x3200, 1};
    a.route_counts = (lie_cuda_span){(void *)(uintptr_t)0x3300, 1};
    profile = (lie_qwen4exp_dispatch_profile){0};
    used = 0;
    assert(lie_cuda_qwen4exp_moe_enqueue(&a, &e) == LIE_OK);
    assert(used == 8u && profile.moe[LIE_CUDA_QMM_PREFILL][1][0].direct == 1u);
    for (uint32_t i = 0; i < used; ++i) assert(order[i] == (int)i + 1);
    assert(setenv("LIE_DIAG_SPARK_Q4_COMPACT_ROUTES", "1", 1) == 0);
    expected_q4_tile = LIE_CUDA_EXPERT_Q4_COMPACT_ROUTE_TILE;
    expected_q4_items = 6145u;
    used = 0;
    assert(lie_cuda_qwen4exp_moe_enqueue(&a, &e) == LIE_OK);
    assert(used == 8u && profile.moe[LIE_CUDA_QMM_PREFILL][1][0].direct == 2u);
    for (uint32_t i = 0; i < used; ++i) assert(order[i] == (int)i + 1);
    assert(unsetenv("LIE_DIAG_SPARK_Q4_SHARED_Q8_PREFILL") == 0);
    a.shared_gate.type = a.shared_up.type = a.shared_down.type = LIE_GGUF_Q8_0;
    expected_q4_shared_prefill = 1u;
    used = 0;
    assert(lie_cuda_qwen4exp_moe_enqueue(&a, &e) == LIE_OK);
    assert(used == 8u && profile.moe[LIE_CUDA_QMM_PREFILL][1][0].direct == 3u);
    for (uint32_t i = 0; i < used; ++i) assert(order[i] == (int)i + 1);
    assert(setenv("LIE_DIAG_SPARK_Q4_SHARED_Q8_PREFILL", "0", 1) == 0);
    expected_q4_shared_prefill = 0u;
    used = 0;
    assert(lie_cuda_qwen4exp_moe_enqueue(&a, &e) == LIE_OK && used == 8u);
    assert(setenv("LIE_DIAG_SPARK_Q4_SHARED_Q8_PREFILL", "1", 1) == 0);
    a.shared_down.fp8_prefill_budget_bytes = 4096u;
    used = 0;
    assert(lie_cuda_qwen4exp_moe_enqueue(&a, &e) == LIE_OK && used == 8u);
    a.shared_down.fp8_prefill_budget_bytes = 0u;
    expected_q4_shared_prefill = expected_grouped = 0u;
    a.route_members = a.route_items = a.route_counts = (lie_cuda_span){0};
    a.rows = expected_rows = 2047u;
    used = 0;
    assert(lie_cuda_qwen4exp_moe_enqueue(&a, &e) == LIE_OK && used == 7u);
    a.mode = LIE_CUDA_QMM_DECODE;
    a.rows = expected_rows = expected_q4_output_f32 = 1u;
    used = 0;
    assert(c1_q4_decode_calls == 0);
    assert(lie_cuda_qwen4exp_moe_enqueue(&a, &e) == LIE_OK && used == 7u);
    assert(c1_q4_decode_calls == 1);
    a.mode = LIE_CUDA_QMM_PREFILL;
    expected_q4_output_f32 = 0;
    used = 0;
    assert(lie_cuda_qwen4exp_moe_enqueue(&a, &e) == LIE_OK && used == 7u);
    assert(c1_q4_decode_calls == 1);
    return 0;
}
