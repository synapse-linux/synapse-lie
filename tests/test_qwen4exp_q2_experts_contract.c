/* SPDX-License-Identifier: MIT */
/* Host-only launch geometry checks for the Qwen4Exp tiled Q2 operators. */
#include "lie/cuda_qwen4exp_q2_experts.h"
#include "cuda_spark_prefill_policy.h"
#include "cuda_spark_iq2_header_cache.h"
#include "cuda_spark_q2_native_params.h"
#include <assert.h>

/* Use disjoint opaque device addresses, without reading any operand. */
static lie_cuda_span loan(unsigned index,uint64_t bytes) {
    return (lie_cuda_span){(void *)((uintptr_t)index<<28),bytes};
}

static void check_packed_lengths(lie_cuda_qwen4exp_gate_up_args gate,
                                 lie_cuda_qwen4exp_expert_args down) {
    const unsigned lengths[]={532u,1220u,1884u,2047u,2048u,2049u};
    for(unsigned i=0;i<sizeof(lengths)/sizeof(*lengths);++i) {
        const unsigned n=lengths[i];
        lie_cuda_expert_plan p=gate.route_plan;
        p.rows=n;
        p.picks=loan(1,n*11u*4u);
        lie_cuda_expert_plan_sizes z;
        assert(lie_cuda_expert_plan_layout(&p,&z,NULL)==LIE_OK);
        assert(z.tile==64u&&z.pairs==n*11u);
        p.members=loan(2,z.members_bytes);
        p.items=loan(3,z.items_bytes);
        p.counts=loan(4,z.counts_bytes);
        p.rank=loan(5,z.rank_bytes);
        p.hist=loan(6,z.hist_bytes);
        gate.rows=down.rows=n;
        gate.expert_ids=down.expert_ids=p.picks;
        gate.route_plan=down.route_plan=p;
        down.stream=p.stream;
        gate.x=loan(7,n*2560u*2u);
        gate.output=down.x=loan(8,n*11u*640u*2u);
        down.output=loan(9,n*11u*2560u*2u);
        gate.status=down.status=loan(10,4u);
        gate.packed_gate_up=loan(11,2u*512u*640u*10u*66u);
        down.packed_weights=loan(13,512u*2560u*3u*84u);
        lie_cuda_qwen4exp_gate_up_sizes gs;
        lie_cuda_qwen4exp_expert_sizes ds;
        assert(lie_cuda_qwen4exp_gate_up_validate(&gate,&gs,NULL)==LIE_OK);
        assert(lie_cuda_qwen4exp_expert_validate(&down,&ds,NULL)==LIE_OK);
        assert(gs.grid_output==5u&&ds.grid_output==20u);
        assert(gs.grid_groups==z.max_items&&ds.grid_groups==z.max_items);
        assert(lie_spark_iq2_header_cache_eligible(&gate)==(n==2048u));
        assert(lie_spark_q2_native_params_model_eligible(&down)==(n==2048u));
    }
}

int main(void) {
    lie_spark_expert_prefill_shape shape=lie_spark_expert_prefill_launch(64u,640u,1u,1u,1u);
    assert(shape.bm==64u&&shape.bn==128u&&shape.threads==256u);
    assert(shape.x_stages==3u&&shape.weight_stages==2u&&shape.shared_bytes==69632u);
    shape=lie_spark_expert_prefill_launch(64u,2560u,1u,0u,1u);
    assert(shape.x_stages==3u&&shape.weight_stages==2u&&shape.shared_bytes==47104u);
    shape=lie_spark_expert_prefill_launch(16u,640u,1u,1u,1u);
    assert(shape.bm==16u&&shape.x_stages==4u&&shape.weight_stages==3u&&shape.shared_bytes==33536u);
    shape=lie_spark_expert_prefill_launch(64u,640u,0u,1u,1u);
    assert(shape.x_stages==3u&&shape.weight_stages==2u&&shape.shared_bytes==69632u);
    lie_error error={0};
    lie_cuda_qwen4exp_expert_args down={
        .abi_version=LIE_CUDA_QWEN4EXP_Q2_EXPERTS_ABI,
        .struct_bytes=sizeof(down),.rows=1,.output_rows=2560,
        .physical_k=768,.logical_k=640,.input_stride=640,.experts=512,
        .top_k=11,.weight_type=LIE_CUDA_QWEN4EXP_EXPERT_Q2_K,
        .shared_expert_id=512,.input_per_route=1,.output_bf16=1};
    lie_cuda_qwen4exp_expert_sizes down_sizes;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_OK);
    assert(down_sizes.grid_rows==11);
    assert(down_sizes.grid_output==80);
    assert(down_sizes.output_bytes==(uint64_t)11*2560*2);

    /* Grouped prefill computes the full 16-route item with one Tensor Core
     * tile while retaining the original ID extent. */
    int32_t grouped_ids[22] = {0};
    lie_cuda_expert_plan grouped_plan={
        .abi_version=LIE_CUDA_EXPERT_ABI,.struct_bytes=sizeof(grouped_plan),
        .rows=2,.slots=11,.experts=513,.prefill=1,.stream=&grouped_plan,
        .picks={grouped_ids,sizeof(grouped_ids)},.route_tile=16};
    down.rows=2;down.grouped_prefill=1;down.stream=&grouped_plan;
    down.expert_ids=grouped_plan.picks;down.route_plan=grouped_plan;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_OK);
    assert(down_sizes.grid_groups==23);
    assert(down_sizes.grid_output==40);
    assert(down_sizes.route_plan.max_items==23);
    down.abi_version=4u;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_INVALID);
    down.abi_version=LIE_CUDA_QWEN4EXP_Q2_EXPERTS_ABI;

    lie_cuda_qwen4exp_gate_up_args gate_up={
        .abi_version=LIE_CUDA_QWEN4EXP_GATE_UP_ABI,
        .struct_bytes=sizeof(gate_up),.rows=2,.output_rows=640,
        .physical_k=2560,.input_stride=2560,.experts=512,.top_k=11,
        .shared_expert_id=512,.swiglu_limit=7.0f};
    gate_up.stream=&gate_up;
    grouped_plan.stream=&gate_up;
    lie_cuda_qwen4exp_gate_up_sizes gate_up_sizes;
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_OK);
    assert(gate_up_sizes.grid_rows==22);
    assert(gate_up_sizes.grid_output==20);
    assert(gate_up_sizes.output_bytes==(uint64_t)22*640*2);

    gate_up.grouped_prefill=1;gate_up.expert_ids=grouped_plan.picks;
    gate_up.route_plan=grouped_plan;
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_OK);
    assert(gate_up_sizes.grid_groups==23);
    assert(gate_up_sizes.grid_output==10);
    assert(gate_up_sizes.route_plan.max_items==23);
    gate_up.abi_version=2u;
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_INVALID);
    gate_up.abi_version=LIE_CUDA_QWEN4EXP_GATE_UP_ABI;

    grouped_plan.route_tile=0;
    gate_up.route_plan=grouped_plan;
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_OK);
    assert(gate_up_sizes.route_plan.tile==64u&&gate_up_sizes.grid_groups==22u);
    assert(gate_up_sizes.grid_output==5u);
    check_packed_lengths(gate_up,down);
    gate_up.packed_gate_up=(lie_cuda_span){(void *)(uintptr_t)0x90000000u,
        UINT64_C(2)*512u*640u*10u*66u};
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_OK);
    assert(gate_up_sizes.packed_gate_up_bytes==gate_up.packed_gate_up.bytes);
    gate_up.packed_gate_up_kind=LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED;
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_OK);
    const uint64_t expanded_bytes=UINT64_C(512)*20u*10u*12416u;
    assert(gate_up_sizes.packed_gate_up_bytes==expanded_bytes);
    gate_up.packed_gate_up_kind=LIE_EXPERT_PACK_Q2_DOWN;
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_INVALID);
    gate_up.packed_gate_up_kind=0u;
    gate_up.packed_gate_up.bytes=0u;
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_INVALID);
    gate_up.packed_gate_up.bytes=UINT64_C(2)*512u*640u*10u*66u;
    gate_up.grouped_prefill=0u;
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_OK);
    assert(gate_up_sizes.grid_output==20u);
    gate_up.grouped_prefill=1u;gate_up.packed_gate_up=(lie_cuda_span){0};
    down.route_plan=grouped_plan;
    down.route_plan.stream=down.stream;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_OK);
    assert(down_sizes.route_plan.tile==64u&&down_sizes.grid_groups==22u);
    assert(down_sizes.grid_output==20u);
    down.packed_weights=(lie_cuda_span){(void *)(uintptr_t)0x90000000u,
        UINT64_C(512)*2560u*3u*84u};
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_OK);
    assert(down_sizes.packed_weight_bytes==down.packed_weights.bytes);
    down.packed_weights.bytes=0u;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_INVALID);
    down.packed_weights.bytes=UINT64_C(512)*2560u*3u*84u;
    down.logical_k=639u;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_INVALID);
    down.logical_k=640u;
    down.grouped_prefill=0u;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_OK);
    assert(down_sizes.grid_output==80u);
    down.grouped_prefill=1u;down.packed_weights=(lie_cuda_span){0};

    /* An explicit final prefill chunk can contain one token. Both expert
     * projections must retain prefill arithmetic and its grouped route plan. */
    grouped_plan.rows=1u;
    grouped_plan.picks.bytes=11u*sizeof(int32_t);
    gate_up.rows=1u;gate_up.expert_ids=grouped_plan.picks;
    gate_up.route_plan=grouped_plan;
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_OK);
    assert(gate_up_sizes.route_plan.pairs==11u&&gate_up_sizes.grid_groups==11u);
    down.rows=1u;down.expert_ids=grouped_plan.picks;down.route_plan=grouped_plan;
    down.route_plan.stream=down.stream;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_OK);
    assert(down_sizes.route_plan.pairs==11u&&down_sizes.grid_groups==11u);

    grouped_plan.route_tile=64;
    gate_up.route_plan=grouped_plan;
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_INVALID);

    const lie_cuda_qwen4exp_expert_launch prepared={
        LIE_CUDA_QWEN4EXP_EXPERT_LAUNCH_ABI,sizeof(prepared),4u,8u,2u,3u,5u,8u,2u,3u,5u,0};
    grouped_plan.prefill=0u;grouped_plan.route_tile=0u;
    gate_up.grouped_prefill=0u;gate_up.grouped_decode=1u;
    gate_up.decode_launch=prepared;gate_up.route_plan=grouped_plan;
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_OK);
    assert(gate_up_sizes.route_plan.tile==16u&&gate_up_sizes.grid_output==20u);
    gate_up.packed_gate_up=(lie_cuda_span){(void *)(uintptr_t)0x90000000u,
        UINT64_C(2)*512u*640u*10u*66u};
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_OK);
    gate_up.packed_gate_up=(lie_cuda_span){0};
    down.grouped_prefill=0u;down.grouped_decode=1u;down.decode_launch=prepared;
    down.route_plan=grouped_plan;down.route_plan.stream=down.stream;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_OK);
    assert(down_sizes.route_plan.tile==16u&&down_sizes.grid_output==80u);
    down.packed_weights=(lie_cuda_span){(void *)(uintptr_t)0x90000000u,
        UINT64_C(512)*2560u*3u*84u};
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_OK);
    down.packed_weights=(lie_cuda_span){0};
    down.decode_launch.q2_blocks=0u;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_INVALID);
    down.decode_launch=prepared;down.grouped_prefill=1u;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_INVALID);
    down.grouped_prefill=0u;down.route_plan.prefill=1u;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_INVALID);
    down.grouped_decode=0u;

    /* The tiled launch must cover a short last output tile without overrun. */
    down.rows=1;down.output_rows=5;down.physical_k=256;down.logical_k=250;
    down.input_stride=250;down.experts=8;down.top_k=4;
    down.weight_type=LIE_CUDA_QWEN4EXP_EXPERT_Q2_K;
    down.shared_expert_id=8;down.grouped_prefill=0;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_OK);
    assert(down_sizes.grid_output==1);
    assert(down_sizes.output_bytes==(uint64_t)4*5*2);
    /* Q8 shared down uses logical K, never the routed Q2 padding. Reject a
     * partial loan and unsupported geometry before any device operation. */
    down.logical_k=640u;down.physical_k=768u;down.input_stride=640u;
    down.shared_weights=(lie_cuda_span){(void *)(uintptr_t)0x90000000u,5u*20u*34u};
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_OK);
    assert(down_sizes.shared_weight_bytes==5u*20u*34u);
    down.input_per_route=0u;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_INVALID);
    down.input_per_route=1u;down.logical_k=639u;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_INVALID);
    down.logical_k=640u;down.shared_weights.bytes=0u;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_INVALID);
    down.shared_weights.bytes=5u*20u*34u;
    down.x=(lie_cuda_span){(void *)(uintptr_t)0x10000000u,4u*640u*2u};
    down.weights=(lie_cuda_span){(void *)(uintptr_t)0x20000000u,8u*5u*3u*84u};
    down.expert_ids=(lie_cuda_span){(void *)(uintptr_t)0x30000000u,4u*4u};
    down.output=(lie_cuda_span){(void *)(uintptr_t)0x40000000u,4u*5u*2u};
    down.status=(lie_cuda_span){(void *)(uintptr_t)0x50000000u,4u};
    assert(lie_cuda_qwen4exp_expert_validate(&down,&down_sizes,&error)==LIE_OK);
    --down.shared_weights.bytes;
    assert(lie_cuda_qwen4exp_expert_validate(&down,&down_sizes,&error)==LIE_INVALID);
    ++down.shared_weights.bytes;down.shared_weights.data=down.output.data;
    assert(lie_cuda_qwen4exp_expert_validate(&down,&down_sizes,&error)==LIE_INVALID);
    gate_up.grouped_decode=0u;
    gate_up.shared_gate_weights=(lie_cuda_span){(void *)(uintptr_t)0x80000000u,640u*80u*34u};
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_INVALID);
    gate_up.shared_up_weights=(lie_cuda_span){(void *)(uintptr_t)0x81000000u,640u*80u*34u};
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_OK);
    assert(gate_up_sizes.shared_gate_weight_bytes==640u*80u*34u);
    gate_up.shared_gate_weights.bytes=0u;
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_INVALID);
    /* Detect short expanded storage and overlap beyond the old packed extent. */
    gate_up.shared_gate_weights=gate_up.shared_up_weights=(lie_cuda_span){0};
    gate_up.grouped_prefill=gate_up.grouped_decode=0u;
    gate_up.packed_gate_up_kind=LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED;
    gate_up.packed_gate_up=(lie_cuda_span){(void *)(uintptr_t)0x90000000u,expanded_bytes};
    gate_up.x=(lie_cuda_span){(void *)(uintptr_t)0x10000000u,5120u};
    gate_up.expert_ids=(lie_cuda_span){(void *)(uintptr_t)0x20000000u,44u};
    gate_up.output=(lie_cuda_span){(void *)(uintptr_t)0x30000000u,11u*640u*2u};
    gate_up.status=(lie_cuda_span){(void *)(uintptr_t)0x40000000u,4u};
    assert(lie_cuda_qwen4exp_gate_up_validate(&gate_up,&gate_up_sizes,&error)==LIE_OK);
    --gate_up.packed_gate_up.bytes;
    assert(lie_cuda_qwen4exp_gate_up_validate(&gate_up,&gate_up_sizes,&error)==LIE_INVALID);
    ++gate_up.packed_gate_up.bytes;
    gate_up.status.data=(void *)((uintptr_t)gate_up.packed_gate_up.data+expanded_bytes-4u);
    assert(lie_cuda_qwen4exp_gate_up_validate(&gate_up,&gate_up_sizes,&error)==LIE_INVALID);
    gate_up.packed_gate_up=(lie_cuda_span){0};
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_INVALID);
    return 0;
}
