/* SPDX-License-Identifier: MIT */
#include "deepseek41_pool2_reference.h"
#include "lie/deepseek41_pool2.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t bits(float value){uint32_t result;memcpy(&result,&value,sizeof(result));return result;}

static void test_even_start_pair_and_last_even_carry(void){
    const float kv[]={1,2,3,10,20,30,100,200,300};
    const float scores[]={0,0,0,0,0,0,0,0,0};
    const float previous_kv[]={-5,-6,-7},previous_scores[]={-4,-4,-4};
    float output[3]={-1,-1,-1},next_kv[3]={-2,-2,-2},next_scores[3]={-3,-3,-3};
    uint32_t pairs=UINT32_MAX;lie_error error={{0}};
    assert(lie_deepseek41_pool2_reference(kv,9,scores,9,previous_kv,previous_scores,3,
        3,3,4,output,3,next_kv,next_scores,3,&pairs,&error)==LIE_OK);
    assert(pairs==1&&output[0]==5.5f&&output[1]==11.0f&&output[2]==16.5f);
    assert(next_kv[0]==100&&next_kv[1]==200&&next_kv[2]==300);
    assert(next_scores[0]==0&&next_scores[1]==0&&next_scores[2]==0);
}

static void test_odd_start_consumes_previous_and_carries_next_even_row(void){
    const float kv[]={9,1,12,14};
    const float scores[]={0,1.0986123f,-2,3};
    const float previous_kv[]={3,9},previous_scores[]={1.0986123f,0};
    float output[2]={-1,-1},next_kv[2]={-2,-2},next_scores[2]={-3,-3};
    uint32_t pairs=0;
    assert(lie_deepseek41_pool2_reference(kv,4,scores,4,previous_kv,previous_scores,2,
        2,2,5,output,2,next_kv,next_scores,2,&pairs,NULL)==LIE_OK);
    assert(pairs==1&&output[0]==4.5f&&output[1]==3.0f);
    assert(next_kv[0]==12&&next_kv[1]==14);
    assert(next_scores[0]==-2&&next_scores[1]==3);
}

static void test_single_even_row_carries_without_emitting(void){
    const float kv[]={7,11},scores[]={-2,4},previous_kv[]={13,17},previous_scores[]={8,9};
    float output[2]={21,22},next_kv[2]={-1,-1},next_scores[2]={-3,-3};
    uint32_t pairs=UINT32_MAX;
    assert(lie_deepseek41_pool2_reference(kv,2,scores,2,previous_kv,previous_scores,2,
        2,1,8,NULL,0,next_kv,next_scores,2,&pairs,NULL)==LIE_OK);
    assert(pairs==0&&output[0]==21&&output[1]==22);
    assert(next_kv[0]==7&&next_kv[1]==11&&next_scores[0]==-2&&next_scores[1]==4);
}

static void test_single_odd_row_uses_previous_and_retains_carry(void){
    const float kv[]={10},scores[]={100},previous_kv[]={2},previous_scores[]={-100};
    float output[1]={-1},next_kv[1]={-2},next_scores[1]={-3};uint32_t pairs=0;
    assert(lie_deepseek41_pool2_reference(kv,1,scores,1,previous_kv,previous_scores,1,
        1,1,9,output,1,next_kv,next_scores,1,&pairs,NULL)==LIE_OK);
    assert(pairs==1&&output[0]==10.0f);
    assert(next_kv[0]==2&&next_scores[0]==-100);
}

static void test_stable_softmax_and_bf16_rounding(void){
    const float kv[]={1.00390625f,9.0f},scores[]={-100,100},previous_kv[]={0},previous_scores[]={0};
    float output[1]={-1},next_kv[1]={-2},next_scores[1]={-3};uint32_t pairs=0;
    assert(lie_deepseek41_pool2_reference(kv,2,scores,2,previous_kv,previous_scores,1,
        1,2,20,output,1,next_kv,next_scores,1,&pairs,NULL)==LIE_OK);
    assert(pairs==1&&bits(output[0])==bits(9.0f));
    assert(next_kv[0]==1.00390625f&&next_scores[0]==-100.0f);
}

static void test_bf16_round_to_even_at_pool_boundary(void){
    const float kv[]={1.0f,-1.0f,1.0078125f,-1.0078125f};
    const float scores[]={0,0,0,0},previous_kv[]={0,0},previous_scores[]={0,0};
    float output[2]={-1,-1},next_kv[2]={-2,-2},next_scores[2]={-3,-3};uint32_t pairs=0;
    assert(lie_deepseek41_pool2_reference(kv,4,scores,4,previous_kv,previous_scores,2,
        2,2,20,output,2,next_kv,next_scores,2,&pairs,NULL)==LIE_OK);
    assert(pairs==1&&bits(output[0])==bits(1.0f)&&bits(output[1])==bits(-1.0f));
}

static void test_invalid_inputs_are_nonmutating(void){
    float kv[]={1,2},scores[]={0,0},previous_kv[]={3},previous_scores[]={4};
    float output[]={5},next_kv[]={6},next_scores[]={7};uint32_t pairs=8;
    const float original_output=output[0],original_next_kv=next_kv[0],original_next_scores=next_scores[0];
    assert(lie_deepseek41_pool2_reference(kv,2,scores,2,previous_kv,previous_scores,1,
        1,2,0,output,0,next_kv,next_scores,1,&pairs,NULL)==LIE_INVALID);
    assert(output[0]==original_output&&next_kv[0]==original_next_kv&&
           next_scores[0]==original_next_scores&&pairs==8);
    assert(lie_deepseek41_pool2_reference(kv,2,scores,2,previous_kv,previous_scores,1,
        0,2,0,output,1,next_kv,next_scores,1,&pairs,NULL)==LIE_INVALID);
    assert(lie_deepseek41_pool2_reference(kv,2,scores,2,previous_kv,previous_scores,1,
        1,1,UINT32_MAX,output,1,next_kv,next_scores,1,&pairs,NULL)==LIE_INVALID);
    scores[1]=NAN;
    assert(lie_deepseek41_pool2_reference(kv,2,scores,2,previous_kv,previous_scores,1,
        1,2,0,output,1,next_kv,next_scores,1,&pairs,NULL)==LIE_INVALID);
    scores[1]=0;
    assert(lie_deepseek41_pool2_reference(kv,2,scores,2,previous_kv,previous_scores,1,
        1,2,0,output,1,output,next_scores,1,&pairs,NULL)==LIE_INVALID);
    assert(output[0]==original_output&&next_kv[0]==original_next_kv&&
           next_scores[0]==original_next_scores&&pairs==8);
}

static void test_device_plan(void) {
    lie_deepseek41_pool2_request request = {512, 0, 1};
    lie_deepseek41_pool2_plan plan;
    const lie_deepseek41_pool2_buffers buffers = {
        .kv = {(void *)(uintptr_t)0x1000, 8192}, .scores = {(void *)(uintptr_t)0x3000, 8192},
        .previous_kv = {(void *)(uintptr_t)0x5000, 2048},
        .previous_scores = {(void *)(uintptr_t)0x5800, 2048},
        .output = {(void *)(uintptr_t)0x6000, 4096}
    };
    lie_deepseek41_pool2_buffers no_output = buffers;
    no_output.output = (lie_deepseek41_device_span){0};
    assert(lie_deepseek41_pool2_bind(&request, &no_output, &plan));
    assert(plan.output_at == 0 && plan.pairs == 0 && plan.pool.x == 0 &&
           plan.carry.x == 2 && plan.carry_row == 0);
    request.start = 1;
    assert(lie_deepseek41_pool2_bind(&request, &buffers, &plan));
    assert(plan.output_at == 0 && plan.pairs == 1 && plan.pool.x == 2 &&
           plan.carry.x == 0 && plan.carry_row == UINT32_MAX);
    assert(!lie_deepseek41_pool2_bind(&request, &no_output, &plan));
    request.start = 7;
    request.rows = 3;
    assert(lie_deepseek41_pool2_bind(&request, &buffers, &plan));
    assert(plan.output_at == 3 && plan.pairs == 2 && plan.pool.x == 4 &&
           plan.carry.x == 2 && plan.carry_row == 1);
    const lie_deepseek41_pool2_plan saved = plan;
    lie_deepseek41_pool2_buffers alias = buffers;
    alias.output = alias.previous_kv;
    alias.output.bytes = 4096;
    assert(!lie_deepseek41_pool2_bind(&request, &alias, &plan));
    request.start = 1048575;
    assert(!lie_deepseek41_pool2_plan_make(&request, &plan));
    assert(plan.output_at == saved.output_at && plan.carry_row == saved.carry_row);
    for (uint32_t start = 0; start < 8; ++start) {
        for (uint32_t first = 1; first < 8; ++first) {
            for (uint32_t second = 1; second < 8; ++second) {
                const lie_deepseek41_pool2_request a = {512, start, first};
                const lie_deepseek41_pool2_request b = {512, start + first, second};
                const lie_deepseek41_pool2_request both = {512, start, first + second};
                lie_deepseek41_pool2_plan p, q, combined;
                assert(lie_deepseek41_pool2_plan_make(&a, &p));
                assert(lie_deepseek41_pool2_plan_make(&b, &q));
                assert(lie_deepseek41_pool2_plan_make(&both, &combined));
                assert(q.output_at == p.output_at + p.pairs);
                assert(combined.pairs == p.pairs + q.pairs && combined.output_at == p.output_at);
                const uint32_t final_row = q.carry_row == UINT32_MAX ? p.carry_row : q.carry_row + first;
                assert(combined.carry_row == final_row);
            }
        }
    }
}

int main(void){
    test_even_start_pair_and_last_even_carry();
    test_odd_start_consumes_previous_and_carries_next_even_row();
    test_single_even_row_carries_without_emitting();
    test_single_odd_row_uses_previous_and_retains_carry();
    test_stable_softmax_and_bf16_rounding();
    test_bf16_round_to_even_at_pool_boundary();
    test_invalid_inputs_are_nonmutating();
    test_device_plan();
    puts("DeepSeek V4.1 pool2 arithmetic oracle: ok; CPU reference only.");
    return 0;
}
