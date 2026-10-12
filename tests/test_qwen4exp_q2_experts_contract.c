/* SPDX-License-Identifier: MIT */
/* Host-only launch geometry checks for the Qwen4Exp tiled Q2 operators. */
#include "lie/cuda_qwen4exp_q2_experts.h"
#include <assert.h>

int main(void) {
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
    down.route_plan=grouped_plan;
    down.route_plan.stream=down.stream;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_OK);
    assert(down_sizes.route_plan.tile==64u&&down_sizes.grid_groups==22u);
    assert(down_sizes.grid_output==20u);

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
        LIE_CUDA_QWEN4EXP_EXPERT_LAUNCH_ABI,sizeof(prepared),4u,8u,2u,0};
    grouped_plan.prefill=0u;grouped_plan.route_tile=0u;
    gate_up.grouped_prefill=0u;gate_up.grouped_decode=1u;
    gate_up.decode_launch=prepared;gate_up.route_plan=grouped_plan;
    assert(lie_cuda_qwen4exp_gate_up_plan(&gate_up,&gate_up_sizes,&error)==LIE_OK);
    assert(gate_up_sizes.route_plan.tile==16u&&gate_up_sizes.grid_output==20u);
    down.grouped_prefill=0u;down.grouped_decode=1u;down.decode_launch=prepared;
    down.route_plan=grouped_plan;down.route_plan.stream=down.stream;
    assert(lie_cuda_qwen4exp_expert_plan(&down,&down_sizes,&error)==LIE_OK);
    assert(down_sizes.route_plan.tile==16u&&down_sizes.grid_output==80u);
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
    return 0;
}
