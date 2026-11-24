/* SPDX-License-Identifier: MIT */
#include "deepseek41_numeric_reference.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t bits(float x){uint32_t out;memcpy(&out,&x,sizeof(out));return out;}
static void test_bf16_round_to_even(void){
    float x[]={1.00390625f,1.01171875f,-1.00390625f,-1.01171875f};lie_error e={{0}};
    assert(lie_deepseek41_activation_reference(x,4,4,1,LIE_DEEPSEEK41_BF16,&e)==LIE_OK);
    assert(bits(x[0])==UINT32_C(0x3f800000));assert(bits(x[1])==UINT32_C(0x3f820000));
    assert(bits(x[2])==UINT32_C(0xbf800000));assert(bits(x[3])==UINT32_C(0xbf820000));
}
static void test_fp8_e4m3_over_pow2_scale(void){
    float x[64]={0};x[0]=448.0f;x[1]=-224.0f;x[2]=1.0f;x[32]=224.0f;x[33]=-112.0f;
    assert(lie_deepseek41_activation_reference(x,64,32,2,LIE_DEEPSEEK41_FP8_E8M0,NULL)==LIE_OK);
    assert(x[0]==448.0f&&x[1]==-224.0f&&x[2]==1.0f);
    assert(x[32]==224.0f&&x[33]==-112.0f);
}
static void test_fp4_e2m1_ties_and_scales(void){
    float e8m0[32]={0};e8m0[0]=6.0f;e8m0[1]=-3.0f;e8m0[2]=2.5f;e8m0[3]=3.5f;e8m0[4]=0.25f;
    assert(lie_deepseek41_activation_reference(e8m0,32,32,1,LIE_DEEPSEEK41_FP4_E8M0,NULL)==LIE_OK);
    assert(e8m0[0]==6.0f&&e8m0[1]==-3.0f&&e8m0[2]==2.0f&&e8m0[3]==4.0f&&e8m0[4]==0.0f);
    float e4m3[16]={0};e4m3[0]=6.0f;e4m3[1]=-3.0f;e4m3[2]=2.5f;e4m3[3]=3.5f;
    assert(lie_deepseek41_activation_reference(e4m3,16,16,1,LIE_DEEPSEEK41_FP4_E4M3,NULL)==LIE_OK);
    assert(e4m3[0]==6.0f&&e4m3[1]==-3.0f&&e4m3[2]==2.0f&&e4m3[3]==4.0f);
}
static void test_refusal_is_nonmutating(void){
    float x[32];for(size_t i=0;i<32;++i)x[i]=(float)i-8.0f;float original[32];memcpy(original,x,sizeof(x));
    assert(lie_deepseek41_activation_reference(x,32,31,1,LIE_DEEPSEEK41_FP8_E8M0,NULL)==LIE_INVALID);
    assert(!memcmp(x,original,sizeof(x)));
    assert(lie_deepseek41_activation_reference(x,31,32,1,LIE_DEEPSEEK41_FP8_E8M0,NULL)==LIE_INVALID);
    assert(!memcmp(x,original,sizeof(x)));
    assert(lie_deepseek41_activation_reference(x,32,32,1,(lie_deepseek41_activation_format)9,NULL)==LIE_INVALID);
    assert(!memcmp(x,original,sizeof(x)));
    x[7]=NAN;memcpy(original,x,sizeof(x));
    assert(lie_deepseek41_activation_reference(x,32,32,1,LIE_DEEPSEEK41_FP4_E8M0,NULL)==LIE_INVALID);
    assert(!memcmp(x,original,sizeof(x)));
}
static void test_device_plans(void) {
    lie_deepseek41_activation_request a = {128u, 3u, LIE_DEEPSEEK41_FP4_E8M0};
    lie_deepseek41_activation_plan activation;
    assert(lie_deepseek41_activation_plan_make(&a, &activation));
    assert(activation.block == 32u && activation.grid.x == 2u && activation.grid.threads == 256u);
    assert(activation.bytes == 384u * sizeof(float));
    a.format = LIE_DEEPSEEK41_FP4_E4M3;
    assert(lie_deepseek41_activation_plan_make(&a, &activation));
    assert(activation.block == 16u && activation.grid.x == 3u);
    a.width = 127u;
    assert(!lie_deepseek41_activation_plan_make(&a, &activation));
    assert(activation.block == 16u && activation.grid.x == 3u);
    float aligned[32];
    const lie_deepseek41_device_span span = {aligned, sizeof(aligned)};
    assert(lie_deepseek41_activation_span_valid(span, sizeof(aligned)));
    assert(!lie_deepseek41_activation_span_valid(span, sizeof(aligned) + sizeof(float)));

    lie_deepseek41_rope_request r = {
        .width = 512u, .heads = 32u, .rows = 2u,
        .start = LIE_DEEPSEEK41_PHYSICAL_CONTEXT - 3u, .stride = 2u,
        .inverse = true, .round_before_rotation = true
    };
    lie_deepseek41_rope_plan linear, compressed;
    assert(lie_deepseek41_rope_plan_make(&r, &linear));
    assert(linear.grid.x == 8u && linear.round.x == 128u);
    assert(linear.bytes == 32768u * sizeof(float));
    assert(linear.frequencies[0] == 1.0f);
    assert(fabsf(linear.frequencies[8] - 0.1f) < 1e-7f);
    r.compressed = true;
    r.round_before_rotation = false;
    assert(lie_deepseek41_rope_plan_make(&r, &compressed));
    assert(compressed.grid.x == linear.grid.x && compressed.round.x == 0u);
    assert(compressed.frequencies[0] == 1.0f);
    assert(compressed.frequencies[8] < linear.frequencies[8]);
    assert(fabsf(compressed.frequencies[31] - powf(160000.0f, -31.0f / 32.0f) / 16.0f) < 1e-12f);
    r.stride = 3u;
    assert(!lie_deepseek41_rope_plan_make(&r, &compressed));
    assert(compressed.grid.x == 8u && compressed.round.x == 0u);
}

int main(void) {
    test_bf16_round_to_even();
    test_fp8_e4m3_over_pow2_scale();
    test_fp4_e2m1_ties_and_scales();
    test_refusal_is_nonmutating();
    test_device_plans();
    puts("DeepSeek V4.1 activation arithmetic and launch contracts: ok (host only).");
    return 0;
}
