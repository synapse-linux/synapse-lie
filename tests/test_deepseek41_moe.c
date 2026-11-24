/* SPDX-License-Identifier: MIT */
#include "deepseek41_moe_reference.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int near(float a,float b,float tolerance) {return fabsf(a-b)<=tolerance;}
static void test_clamp_weight_and_down_order(void) {
    const float input[]={1.f,2.f};
    const int32_t selected[]={0,1};
    const float route[]={.25f,.5f};
    const float gate_w[]={2.f,3.f,0.f,-2.f};
    const float up_w[]={2.f,0.f,-1.f,-1.f};
    const float down_w[]={2.f,3.f};
    float gate[2]={0},up[2]={0},mid[2]={0},down[2]={0},output[1]={0};
    const lie_deepseek41_moe_reference_args args={
        .input_width=2,.expert_width=1,.output_width=1,.experts=2,.top_k=2,
        .swiglu_clamp=1.f,.input=input,.input_count=2,.selected=selected,.selected_count=2,
        .route_weights=route,.route_weight_count=2,.gate_weights=gate_w,.gate_weight_count=4,
        .up_weights=up_w,.up_weight_count=4,.down_weights=down_w,.down_weight_count=2,
        .gate=gate,.gate_count=2,.up=up,.up_count=2,.mid=mid,.mid_count=2,
        .down=down,.down_count=2,.output=output,.output_count=1};
    lie_error error={{0}};
    assert(lie_deepseek41_moe_f32_reference(&args,&error)==LIE_OK);
    assert(gate[0]==1.f); /* upper-clamped */
    assert(gate[1]==-4.f); /* gate has no lower clamp */
    assert(up[0]==1.f&&up[1]==-1.f); /* symmetric up clamp */
    const float expected_mid0=(1.f/(1.f+expf(-1.f)))*.25f;
    const float expected_mid1=(-4.f/(1.f+expf(4.f)))*-1.f*.5f;
    assert(near(mid[0],expected_mid0,1.e-7f));
    assert(near(mid[1],expected_mid1,1.e-7f));
    assert(near(down[0],2.f*expected_mid0,1.e-7f));
    assert(near(down[1],3.f*expected_mid1,1.e-7f));
    assert(near(output[0],down[0]+down[1],1.e-7f));
}
static void test_route_weight_precedes_down_projection(void) {
    const float input[]={1.f},route[]={.75f};
    const int32_t selected[]={0};
    const float gate_w[]={1.f,1.f,1.f},up_w[]={1.f,1.f,1.f};
    const float down_w[]={16777216.f,1.f,-16777216.f};
    float gate[3]={0},up[3]={0},mid[3]={0},down[1]={0},output[1]={0};
    const lie_deepseek41_moe_reference_args args={
        .input_width=1,.expert_width=3,.output_width=1,.experts=1,.top_k=1,
        .swiglu_clamp=0.f,.input=input,.input_count=1,.selected=selected,.selected_count=1,
        .route_weights=route,.route_weight_count=1,.gate_weights=gate_w,.gate_weight_count=3,
        .up_weights=up_w,.up_weight_count=3,.down_weights=down_w,.down_weight_count=3,
        .gate=gate,.gate_count=3,.up=up,.up_count=3,.mid=mid,.mid_count=3,
        .down=down,.down_count=1,.output=output,.output_count=1};
    assert(lie_deepseek41_moe_f32_reference(&args,NULL)==LIE_OK);
    assert(mid[0]==mid[1]&&mid[1]==mid[2]);
    /* Scaling mid first preserves this unit in the F32 dot; scaling the
     * unweighted projection after cancellation produces a different result. */
    assert(output[0]==1.f);
    const float silu=1.f/(1.f+expf(-1.f));
    float unweighted_projection=down_w[0]*silu;
    unweighted_projection+=down_w[1]*silu;
    unweighted_projection+=down_w[2]*silu;
    assert(unweighted_projection*route[0]==.75f);
    assert(output[0]!=unweighted_projection*route[0]);
}
static void test_route_slot_sum_order(void) {
    const float input[]={1.f};
    const int32_t selected[]={0,1,2};
    const float route[]={1.f+expf(-1.f),1.f+expf(-1.f),1.f+expf(-1.f)};
    const float gate_w[]={1.f,1.f,1.f},up_w[]={1.f,1.f,1.f};
    const float down_w[]={1.e20f,3.f,-1.e20f};
    float gate[3]={0},up[3]={0},mid[3]={0},down[3]={0},output[1]={0};
    const lie_deepseek41_moe_reference_args args={
        .input_width=1,.expert_width=1,.output_width=1,.experts=3,.top_k=3,
        .swiglu_clamp=0.f,.input=input,.input_count=1,.selected=selected,.selected_count=3,
        .route_weights=route,.route_weight_count=3,.gate_weights=gate_w,.gate_weight_count=3,
        .up_weights=up_w,.up_weight_count=3,.down_weights=down_w,.down_weight_count=3,
        .gate=gate,.gate_count=3,.up=up,.up_count=3,.mid=mid,.mid_count=3,
        .down=down,.down_count=3,.output=output,.output_count=1};
    assert(lie_deepseek41_moe_f32_reference(&args,NULL)==LIE_OK);
    assert(mid[0]==mid[1]&&mid[1]==mid[2]);
    assert(down[0]==-down[2]);
    /* Source order is (large + small) + negative-large, not a tree reduction. */
    assert(output[0]==0.f);
}
static void test_refusal_is_nonmutating(void) {
    float input[]={1.f};
    int32_t selected[]={0};
    const float route[]={1.f},weights[]={1.f};
    float gate[]={77.f},up[]={77.f},mid[]={77.f},down[]={77.f},output[]={77.f};
    lie_deepseek41_moe_reference_args args={
        .input_width=1,.expert_width=1,.output_width=1,.experts=1,.top_k=1,
        .swiglu_clamp=1.f,.input=input,.input_count=1,.selected=selected,.selected_count=1,
        .route_weights=route,.route_weight_count=1,.gate_weights=weights,.gate_weight_count=1,
        .up_weights=weights,.up_weight_count=1,.down_weights=weights,.down_weight_count=1,
        .gate=gate,.gate_count=1,.up=up,.up_count=1,.mid=mid,.mid_count=1,
        .down=down,.down_count=1,.output=output,.output_count=1};
    selected[0]=1;
    assert(lie_deepseek41_moe_f32_reference(&args,NULL)==LIE_INVALID);
    selected[0]=0;args.output_count=0;
    assert(lie_deepseek41_moe_f32_reference(&args,NULL)==LIE_INVALID);
    assert(gate[0]==77.f&&up[0]==77.f&&mid[0]==77.f&&down[0]==77.f&&output[0]==77.f);

    args.output=input;args.output_count=1;
    assert(lie_deepseek41_moe_f32_reference(&args,NULL)==LIE_INVALID);
    assert(input[0]==1.f&&gate[0]==77.f&&up[0]==77.f&&mid[0]==77.f&&down[0]==77.f);
    args.output=output;args.up=gate;
    assert(lie_deepseek41_moe_f32_reference(&args,NULL)==LIE_INVALID);
    assert(gate[0]==77.f&&up[0]==77.f&&mid[0]==77.f&&down[0]==77.f&&output[0]==77.f);

    args.up=up;args.input_width=UINT32_MAX;args.expert_width=UINT32_MAX;
    args.output_width=1;args.experts=2;args.top_k=1;
    assert(lie_deepseek41_moe_f32_reference(&args,NULL)==LIE_RESOURCE_LIMIT);
    assert(gate[0]==77.f&&up[0]==77.f&&mid[0]==77.f&&down[0]==77.f&&output[0]==77.f);
}
int main(void) {
    test_clamp_weight_and_down_order();
    test_route_weight_precedes_down_projection();
    test_route_slot_sum_order();
    test_refusal_is_nonmutating();
    puts("DeepSeek V4.1 routed MoE F32 oracle passed");
    return 0;
}
