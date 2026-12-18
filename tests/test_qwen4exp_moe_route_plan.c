/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_moe.h"
#include "../src/cuda_qwen4exp_moe_profile_internal.h"
#include <assert.h>
#include <stdlib.h>

static int token;

static lie_cuda_qwen4exp_tensor_view view(uint32_t type, uint32_t rank,
                                           uint64_t d0, uint64_t d1,
                                           uint64_t d2) {
    lie_cuda_qwen4exp_tensor_view v = {.encoded = {.data = &token}, .type = type, .rank = rank};
    v.dimensions[0] = d0;
    if (rank > 1u) v.dimensions[1] = d1;
    if (rank > 2u) v.dimensions[2] = d2;
    return v;
}

int main(void) {
    lie_cuda_qwen4exp_moe_args args = {
        .abi_version = LIE_CUDA_QWEN4EXP_MOE_ABI,
        .struct_bytes = sizeof(args),
        .rows = 2,.mode=LIE_CUDA_QMM_PREFILL,
        .input_stride = 2560,
        .swiglu_limit = 7.0f,
        .stream = &args,
        .router = view(LIE_GGUF_F32, 2, 2560, 512, 0),
        .shared_router = view(LIE_GGUF_F32, 1, 2560, 0, 0),
        .gate_experts = view(LIE_GGUF_IQ2_XXS, 3, 2560, 640, 512),
        .up_experts = view(LIE_GGUF_IQ2_XXS, 3, 2560, 640, 512),
        .down_experts = view(LIE_GGUF_Q2_K, 3, 768, 2560, 512),
        .shared_gate = view(LIE_GGUF_Q8_0, 2, 2560, 640, 0),
        .shared_up = view(LIE_GGUF_Q8_0, 2, 2560, 640, 0),
        .shared_down = view(LIE_GGUF_Q8_0, 2, 640, 2560, 0)
    };
    for (uint32_t rows = 1u; rows <= 9u; ++rows) {
        lie_cuda_qwen4exp_moe_args probe = args;
        probe.rows = rows;
        assert(!lie_qwen4exp_moe_shared_gate_decode(&probe));
        probe.mode = LIE_CUDA_QMM_DECODE;
        assert(lie_qwen4exp_moe_shared_gate_decode(&probe) == (rows >= 2u && rows <= 8u));
        probe.shared_router.type = LIE_GGUF_Q8_0;
        assert(!lie_qwen4exp_moe_shared_gate_decode(&probe));
        probe.shared_router = args.shared_router;
        probe.down_experts.type = LIE_GGUF_MXFP4;
        assert(!lie_qwen4exp_moe_shared_gate_decode(&probe));
    }
    lie_cuda_qwen4exp_moe_sizes sizes;
    lie_error error = {0};
    assert(lie_cuda_qwen4exp_moe_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.router_logits_bytes==args.rows*512u*4u);
    assert(sizes.shared_logit_bytes==args.rows*4u);
    assert(sizes.logits_bytes==args.rows*513u*4u);
    assert(sizes.route_plan.pairs == 22u);
    assert(sizes.route_plan.max_items == 22u);
    assert(sizes.route_plan.tile == 64u);
    assert(sizes.route_plan.members_bytes == 22u * 4u);
    assert(sizes.route_plan.items_bytes == 22u * 12u);
    assert(sizes.route_plan.counts_bytes == 12u);
    assert(sizes.route_plan.rank_bytes == 0u);
    assert(sizes.route_plan.hist_bytes == 0u);
    assert(sizes.router_weight_bytes == 2560u * 512u * 4u);
    assert(sizes.shared_router_weight_bytes == 2560u * 4u);
    assert(sizes.shared_gate_weight_bytes == 2560u * 640u / 32u * 34u);
    args.shared_expert_fused=1u;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_OK);

    args.router.type=LIE_GGUF_Q8_0;
    args.shared_router.type=LIE_GGUF_Q8_0;
    args.shared_gate.type=LIE_GGUF_F16;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_INVALID);
    args.shared_expert_fused=0u;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_OK);
    assert(sizes.router_weight_bytes==2560u*512u/32u*34u);
    assert(sizes.shared_gate_weight_bytes==2560u*640u*2u);

    args.rows = 2048u;
    assert(lie_cuda_qwen4exp_moe_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.route_plan.tile == 64u);
    assert(sizes.route_plan.max_items == 865u);
    assert(sizes.route_plan.items_bytes == 865u*12u);

    /* A fixed M2048 joined pair replaces two logit planes with one of
     * equal total size. Its transient operand staging fits in dead down
     * output. Partial prefill and decode still use their separate planes. */
    const uint64_t separate=sizes.shared_gate_logits_bytes+sizes.shared_up_logits_bytes;
    args.shared_pair_layer=48u;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_INVALID);
    args.shared_gate.type=LIE_GGUF_Q8_0;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_OK);
    assert(sizes.shared_gate_logits_bytes==separate&&!sizes.shared_up_logits_bytes);
    assert(sizes.shared_down_bytes>=UINT64_C(1280)*2560u*2u);
    args.shared_pair_layer=49u;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_INVALID);
    args.shared_pair_layer=48u;
    --args.rows;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_OK);
    assert(sizes.shared_gate_logits_bytes==sizes.shared_up_logits_bytes);
    args.rows=1u;
    args.mode=LIE_CUDA_QMM_DECODE;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_OK);
    assert(sizes.shared_gate_logits_bytes==sizes.shared_up_logits_bytes);
    args.mode=LIE_CUDA_QMM_PREFILL;
    args.shared_pair_layer=0u;

    args.rows = 1u;
    args.shared_gate.type=LIE_GGUF_Q8_0;
    assert(lie_cuda_qwen4exp_moe_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.route_plan.pairs == 11u); /* One-row prefill still groups. */
    args.packed_down=(lie_cuda_span){(void *)(uintptr_t)0x90000000u,
        UINT64_C(512)*2560u*3u*84u};
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_OK);
    args.packed_down.bytes=0u;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_INVALID);
    args.packed_down.bytes=UINT64_C(512)*2560u*3u*84u;
    args.mode=LIE_CUDA_QMM_DECODE;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_OK);
    args.packed_gate_up=(lie_cuda_span){(void *)(uintptr_t)0xa0000000u,
        UINT64_C(2)*512u*640u*10u*66u};
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_OK);
    /* A lossless packed replacement retains geometry, never a fake raw span.
     * Both phase plans require the matching packed loan before dispatch. */
    args.gate_experts.encoded=args.up_experts.encoded=args.down_experts.encoded=(lie_cuda_span){0};
    args.gate_experts.packed_only=args.up_experts.packed_only=LIE_EXPERT_PACK_IQ2_PAIR;
    args.down_experts.packed_only=LIE_EXPERT_PACK_Q2_DOWN;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_OK);
    args.mode=LIE_CUDA_QMM_PREFILL;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_OK);
    args.packed_gate_up_kind=LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED;
    /* Old metadata cannot be dispatched with a new physical tile stride. */
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_INVALID);
    args.gate_experts.packed_only=args.up_experts.packed_only=LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED;
    args.packed_gate_up.bytes=UINT64_C(512)*20u*10u*12416u;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_OK);
    assert(sizes.packed_gate_up_bytes==args.packed_gate_up.bytes);
    args.mode=LIE_CUDA_QMM_DECODE;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_OK);
    args.mode=LIE_CUDA_QMM_PREFILL;
    args.packed_gate_up_kind=0u;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_INVALID);
    args.gate_experts.packed_only=args.up_experts.packed_only=LIE_EXPERT_PACK_IQ2_PAIR;
    args.packed_gate_up.bytes=UINT64_C(2)*512u*640u*10u*66u;
    args.down_experts.packed_only=LIE_EXPERT_PACK_IQ2_PAIR;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_INVALID);
    args.down_experts.packed_only=LIE_EXPERT_PACK_Q2_DOWN;
    args.packed_gate_up=(lie_cuda_span){0};
    args.packed_down=(lie_cuda_span){0};
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_INVALID);
    args.gate_experts=view(LIE_GGUF_IQ2_XXS,3,2560,640,512);
    args.up_experts=args.gate_experts;
    args.down_experts=view(LIE_GGUF_Q2_K,3,768,2560,512);
    args.mode=LIE_CUDA_QMM_DECODE;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_OK);
    assert(sizes.shared_down_bytes==2560u*4u);
    assert(sizes.expert_output_bytes==11u*2560u*4u);
    assert(sizes.route_plan.pairs == 0u);
    assert(sizes.route_plan.members_bytes == 0u);
    args.decode_launch=(lie_cuda_qwen4exp_expert_launch){
        LIE_CUDA_QWEN4EXP_EXPERT_LAUNCH_ABI,sizeof(args.decode_launch),4u,8u,2u,3u,5u,8u,2u,3u,5u,0};
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_OK);
    assert(sizes.route_plan.pairs==11u&&sizes.route_plan.tile==16u);
    args.rows=2048u;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_OK);
    assert(sizes.route_plan.tile==16u&&sizes.route_plan.max_items==1921u);
    args.decode_launch.packed_q2_blocks=0u;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_INVALID);
    args.decode_launch.packed_q2_blocks=8u;
    args.decode_launch.gate_up_blocks=0u;
    assert(lie_cuda_qwen4exp_moe_plan(&args,&sizes,&error)==LIE_INVALID);

    args.decode_launch = (lie_cuda_qwen4exp_expert_launch){0};
    args.router.type = args.shared_router.type = LIE_GGUF_F32;
    args.gate_experts = view(LIE_GGUF_Q4_K, 3, 2560, 640, 512);
    args.up_experts = args.gate_experts;
    args.down_experts = view(LIE_GGUF_MXFP4, 3, 640, 2560, 512);
    args.mode = LIE_CUDA_QMM_PREFILL;
    assert(unsetenv("LIE_DIAG_SPARK_Q4_GROUPED_PREFILL") == 0);
    assert(unsetenv("LIE_DIAG_SPARK_Q4_GROUPED_TAIL_PREFILL") == 0);
    assert(unsetenv("LIE_DIAG_SPARK_Q4_COMPACT_ROUTES") == 0);
    assert(lie_cuda_qwen4exp_moe_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.route_plan.pairs == (LIE_SPARK_Q4_GROUPED_PREFILL ? 2048u * 11u : 0u));
    assert(setenv("LIE_DIAG_SPARK_Q4_GROUPED_PREFILL", "0", 1) == 0);
    assert(lie_cuda_qwen4exp_moe_plan(&args, &sizes, &error) == LIE_OK);
    assert(!sizes.route_plan.pairs);
    assert(setenv("LIE_DIAG_SPARK_Q4_GROUPED_PREFILL", "1", 1) == 0);
    assert(lie_cuda_qwen4exp_moe_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.route_plan.pairs == 2048u * 11u && sizes.route_plan.tile == 16u);
    assert(sizes.route_plan.max_items == 1921u && sizes.route_plan.hist_bytes > 0u);
    /* Check full validation using symbolic, nonoverlapping device loans. */
    lie_cuda_span *loans[] = {
        &args.x, &args.router.encoded, &args.shared_router.encoded,
        &args.gate_experts.encoded, &args.up_experts.encoded, &args.down_experts.encoded,
        &args.shared_gate.encoded, &args.shared_up.encoded, &args.shared_down.encoded,
        &args.router_logits, &args.shared_logit, &args.logits, &args.expert_ids,
        &args.route_weights, &args.routed_activations, &args.shared_gate_logits,
        &args.shared_up_logits, &args.shared_activations, &args.shared_down_output,
        &args.expert_outputs, &args.status, &args.route_members, &args.route_items,
        &args.route_counts, &args.route_rank, &args.route_hist
    };
    const uint64_t bytes[] = {
        sizes.input_bytes, sizes.router_weight_bytes, sizes.shared_router_weight_bytes,
        sizes.gate_weight_bytes, sizes.up_weight_bytes, sizes.down_weight_bytes,
        sizes.shared_gate_weight_bytes, sizes.shared_up_weight_bytes, sizes.shared_down_weight_bytes,
        sizes.router_logits_bytes, sizes.shared_logit_bytes, sizes.logits_bytes, sizes.expert_id_bytes,
        sizes.route_weight_bytes, sizes.routed_activation_bytes, sizes.shared_gate_logits_bytes,
        sizes.shared_up_logits_bytes, sizes.shared_activation_bytes, sizes.shared_down_bytes,
        sizes.expert_output_bytes, sizes.status_bytes, sizes.route_plan.members_bytes,
        sizes.route_plan.items_bytes, sizes.route_plan.counts_bytes, sizes.route_plan.rank_bytes,
        sizes.route_plan.hist_bytes
    };
    for (size_t i = 0; i < sizeof(loans) / sizeof(*loans); ++i)
        *loans[i] = (lie_cuda_span){(void *)(uintptr_t)((i + 1u) * UINT64_C(0x20000000)), bytes[i]};
    assert(lie_cuda_qwen4exp_moe_validate(&args, &sizes, &error) == LIE_OK);
    assert(setenv("LIE_DIAG_SPARK_Q4_COMPACT_ROUTES", "1", 1) == 0);
    assert(lie_cuda_qwen4exp_moe_validate(&args, &sizes, &error) == LIE_INVALID);
    assert(lie_cuda_qwen4exp_moe_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.route_plan.tile == LIE_CUDA_EXPERT_Q4_COMPACT_ROUTE_TILE);
    assert(sizes.route_plan.max_items == 6145u && sizes.route_plan.items_bytes == 6145u * 12u);
    args.route_items.bytes = sizes.route_plan.items_bytes;
    assert(lie_cuda_qwen4exp_moe_validate(&args, &sizes, &error) == LIE_OK);
    const lie_cuda_span hist = args.route_hist;
    args.route_hist = (lie_cuda_span){0};
    assert(lie_cuda_qwen4exp_moe_validate(&args, &sizes, &error) == LIE_INVALID);
    args.route_hist = hist;
    args.route_hist.data = args.routed_activations.data;
    assert(lie_cuda_qwen4exp_moe_validate(&args, &sizes, &error) == LIE_INVALID);
    args.route_members = args.route_items = args.route_counts = args.route_rank =
        args.route_hist = (lie_cuda_span){0};
    args.rows = 2047u;
    assert(setenv("LIE_DIAG_SPARK_Q4_GROUPED_TAIL_PREFILL", "0", 1) == 0);
    assert(lie_cuda_qwen4exp_moe_plan(&args, &sizes, &error) == LIE_OK);
    assert(!sizes.route_plan.pairs);
    args.rows = 2048u;
    assert(lie_cuda_qwen4exp_moe_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.route_plan.pairs == 2048u * 11u);
    assert(unsetenv("LIE_DIAG_SPARK_Q4_COMPACT_ROUTES") == 0);
    assert(unsetenv("LIE_DIAG_SPARK_Q4_GROUPED_TAIL_PREFILL") == 0);
    const uint32_t tail_rows[] = {512u, 739u, 803u, 1023u, 1024u, 1532u, 2047u};
    for (size_t i = 0; i < sizeof(tail_rows) / sizeof(*tail_rows); ++i) {
        args.rows = tail_rows[i];
        assert(lie_cuda_qwen4exp_moe_plan(&args, &sizes, &error) == LIE_OK);
        assert(sizes.route_plan.pairs == tail_rows[i] * 11u && sizes.route_plan.tile == 16u);
        assert(sizes.route_plan.items_bytes <= 1921u * 12u);
    }
    args.rows = 511u;
    assert(lie_cuda_qwen4exp_moe_plan(&args, &sizes, &error) == LIE_OK);
    assert(!sizes.route_plan.pairs);
    args.rows = 739u;
    assert(setenv("LIE_DIAG_SPARK_Q4_GROUPED_TAIL_PREFILL", "0", 1) == 0);
    assert(lie_cuda_qwen4exp_moe_plan(&args, &sizes, &error) == LIE_OK);
    assert(!sizes.route_plan.pairs);
    assert(unsetenv("LIE_DIAG_SPARK_Q4_GROUPED_TAIL_PREFILL") == 0);
    args.rows = 1532u;
    assert(setenv("LIE_DIAG_SPARK_Q4_GROUPED_PREFILL", "0", 1) == 0);
    assert(lie_cuda_qwen4exp_moe_plan(&args, &sizes, &error) == LIE_OK);
    assert(!sizes.route_plan.pairs);
    assert(setenv("LIE_DIAG_SPARK_Q4_GROUPED_PREFILL", "1", 1) == 0);
    args.mode = LIE_CUDA_QMM_DECODE;
    assert(lie_cuda_qwen4exp_moe_plan(&args, &sizes, &error) == LIE_OK);
    assert(!sizes.route_plan.pairs);
    args.rows = 2048u;
    assert(lie_cuda_qwen4exp_moe_plan(&args, &sizes, &error) == LIE_OK);
    assert(!sizes.route_plan.pairs);
    return 0;
}
