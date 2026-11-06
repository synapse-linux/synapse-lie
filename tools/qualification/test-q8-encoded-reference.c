/* SPDX-License-Identifier: MIT */
/* Synthetic packed operands and checker counterfactuals; no GPU/model claims. */
#include "q8-encoded-reference.h"
#include "lie/qwen_vector.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

static void u16(unsigned char *p, uint16_t value) {
    p[0] = (unsigned char)value;
    p[1] = (unsigned char)(value >> 8);
}

static void fixture(lie_q8_reference_view *v, unsigned pattern) {
    unsigned char *weights = (unsigned char *)v->weights, *input = (unsigned char *)v->input;
    for (uint32_t row = 0; row < v->m; ++row)
        for (uint32_t group = 0; group < v->k / 32; ++group) {
            unsigned char *w = weights + ((size_t)row * (v->k / 32) + group) * 34;
            uint32_t key = row * 59u + group * 83u + 47u;
            uint16_t scale = (uint16_t)(((8 + key % 9) << 10) | (key & 1023u) |
                                      ((key & 1) ? 0x8000u : 0));
            if (pattern == 3) scale = (uint16_t)(1 + key % 1023);
            if (pattern == 4) scale = 0;
            u16(w, scale);
            for (uint32_t j = 0; j < 32; ++j) {
                uint32_t code = row * 71u + group * 43u + j * 29u + 17u;
                if (pattern == 1) code = (j + row + group) % 2 ? 128u : 127u;
                if (pattern == 2 && (j + group) % 5) code = 0;
                w[2 + j] = (unsigned char)code;
            }
        }
    memset(input, 0xa7, v->input_bytes); /* Includes padding not read by K. */
    for (uint32_t group = 0; group < v->k / 32; ++group) {
        unsigned char *x = input + (size_t)group * 36;
        uint32_t key = group * 97u + 29u;
        uint16_t scale = (uint16_t)(((8 + key % 9) << 10) | (key & 1023u));
        if (pattern == 3) scale = (uint16_t)(1 + key % 1023);
        u16(x, scale);
        u16(x + 2, 0x7e01u); /* Auxiliary sum is deliberately not a scale. */
        for (uint32_t j = 0; j < 32; ++j) {
            uint32_t code = group * 19u + j * 67u + 23u;
            if (pattern == 1) code = (j + group) % 2 ? 127u : 128u;
            x[4 + j] = (unsigned char)code;
        }
    }
}

static void known_answer(void) {
    /* Independent hand-priced three-block dot: 2.25 + 36 - 7 = 31.25.
     * Row 1 has inverted codes, row 2 is zero. Both scale fields differ
     * by group, and the auxiliary sum/padded input must remain unused. */
    unsigned char weights[3*3*34]={0},input[16*36];
    memset(input,0xa7,sizeof input);
    for (unsigned group=0;group<3;++group) {
        memset(input+group*36,0,36);u16(input+group*36+2,0x7e01);
    }
    u16(weights,0x3800);u16(input,0x3400);
    weights[2]=2;weights[2+15]=253;weights[2+31]=5;
    input[4]=249;input[4+15]=11;input[4+31]=13;
    u16(weights+34,0xc000);u16(input+36,0x3800);
    weights[34+2+4]=252;input[36+4+4]=9;
    u16(weights+68,0x3400);u16(input+72,0x4000);
    weights[68+2+20]=7;input[72+4+20]=254;
    memcpy(weights+3*34,weights,3*34);
    for (unsigned group=0;group<3;++group)
        for (unsigned j=0;j<32;++j)
            weights[(3+group)*34+2+j]=(unsigned char)(0u-weights[group*34+2+j]);
    lie_q8_reference_view v={weights,input,sizeof weights,sizeof input,96,3,16};
    const float expected[]={31.25f,-31.25f,0.0f};lie_q8_reference_result result;
    assert(lie_q8_reference_check(&v,expected,3,0,0,&result)==LIE_Q8_REFERENCE_PASS);
    assert(result.rows_checked==3 && result.max_abs_error==0);
    const float swapped[]={-31.25f,31.25f,0.0f};
    assert(lie_q8_reference_check(&v,swapped,3,1e-5,1e-9,&result)==LIE_Q8_REFERENCE_MISMATCH);
    assert(result.rows_checked==3 && result.mismatches==2);
    assert(!lie_q8_reference_parent_bits(expected,3,swapped,3));
    assert(!lie_q8_reference_parent_bits(expected,0,expected,0));
    assert(lie_q8_reference_check(&v,NULL,3,1e-5,1e-9,&result)==LIE_Q8_REFERENCE_INVALID);
    /* The wrong active weight scale must fail, not merely print a delta. */
    u16(weights+34,0x3800);
    assert(lie_q8_reference_check(&v,expected,3,1e-5,1e-9,&result)==LIE_Q8_REFERENCE_MISMATCH);
    assert(result.mismatches==1 && result.rows_checked==3);
    assert(lie_q8_reference_check(&v,expected,3,NAN,1e-9,&result)==LIE_Q8_REFERENCE_INVALID);
    assert(lie_q8_reference_check(&v,expected,3,1e-5,-1,&result)==LIE_Q8_REFERENCE_INVALID);
}

int main(void) {
    known_answer();
    const uint32_t shapes[][2] = {{2560,6144},{2560,640},{2560,2560},
        {10240,2560},{512,2560},{128,2560},{13,96},{1,32},{17,544}};
    double decoded;
    assert(lie_q8_reference_half(0x0001,&decoded) && decoded == 0x1p-24);
    assert(lie_q8_reference_half(0x03ff,&decoded) && decoded == 1023.0 * 0x1p-24);
    assert(lie_q8_reference_half(0x0400,&decoded) && decoded == 0x1p-14);
    assert(lie_q8_reference_half(0x3c00,&decoded) && decoded == 1.0);
    assert(lie_q8_reference_half(0xbc00,&decoded) && decoded == -1.0);
    assert(lie_q8_reference_half(0x7bff,&decoded) && decoded == 65504.0);
    assert(lie_q8_reference_half(0x8000,&decoded) && decoded == 0.0 && signbit(decoded));
    assert(!lie_q8_reference_half(0x7c00,&decoded));
    assert(!lie_q8_reference_half(0x7e01,&decoded));
    assert(!lie_q8_reference_half(0xfc00,&decoded));
    size_t checked = 0, defects = 0, cases = 0;
    for (size_t shape = 0; shape < sizeof shapes / sizeof shapes[0]; ++shape) {
        uint32_t m = shapes[shape][0], k = shapes[shape][1];
        lie_qwen_vector_plan plan;
        assert(lie_qwen_vector_native_plan_make(1,m,k,false,&plan));
        assert(plan.route == LIE_QWEN_VECTOR_SINGLE && plan.threads == 32);
        lie_q8_reference_view v = {.k=k,.m=m,.input_stride_blocks=plan.input_stride,
            .weight_bytes=(size_t)m * (k/32) * 34,.input_bytes=(size_t)plan.input_stride * 36};
        unsigned char *w = malloc(v.weight_bytes), *x = malloc(v.input_bytes);
        float *out = malloc((size_t)m * sizeof(float)), *other = malloc((size_t)m * sizeof(float));
        assert(w && x && out && other);v.weights=w;v.input=x;
        for (unsigned pattern = 0; pattern < 5; ++pattern) {
            fixture(&v,pattern);
            /* These rounded synthetic values exercise the checker. They are
             * explicitly not retained parent or device-produced outputs. */
            for (uint32_t row = 0; row < m; ++row) {
                double expected, l1;
                assert(lie_q8_reference_row(&v,row,&expected,&l1)==LIE_Q8_REFERENCE_PASS);
                out[row]=(float)expected;
            }
            lie_q8_reference_result result;
            assert(lie_q8_reference_check(&v,out,m,1e-5,1e-9,&result)==LIE_Q8_REFERENCE_PASS);
            assert(result.rows_checked==m && !result.mismatches);checked+=m;++cases;
            memcpy(other,out,(size_t)m*sizeof(float));
            assert(lie_q8_reference_parent_bits(out,m,other,m));
            uint32_t bits;memcpy(&bits,other+m/2,4);bits^=1u;memcpy(other+m/2,&bits,4);
            assert(!lie_q8_reference_parent_bits(out,m,other,m));++defects;
            /* Detect a row outside the older four-row witness: r=2 for all
             * m>=4. Full comparison must visit and reject the actual element. */
            uint32_t victim=m>3?2:m-1;
            memcpy(other,out,(size_t)m*sizeof(float));other[victim]=NAN;
            assert(lie_q8_reference_check(&v,other,m,1e-5,1e-9,&result)==LIE_Q8_REFERENCE_NONFINITE);
            assert(result.rows_checked==m && result.mismatches==1);++defects;
            memcpy(other,out,(size_t)m*sizeof(float));other[victim]+=65536.0f;
            assert(lie_q8_reference_check(&v,other,m,1e-5,1e-9,&result)==LIE_Q8_REFERENCE_MISMATCH);
            assert(result.rows_checked==m && result.mismatches==1);++defects;
            assert(lie_q8_reference_check(&v,out,m-1,1e-5,1e-9,&result)==LIE_Q8_REFERENCE_INVALID);
            assert(!result.rows_checked);++defects;
        }
        fixture(&v,0);
        double expected, l1;
        unsigned char old=x[0];x[0]=0;unsigned char old_high=x[1];x[1]=0x7c;
        assert(lie_q8_reference_row(&v,0,&expected,&l1)==LIE_Q8_REFERENCE_NONFINITE);++defects;
        x[0]=old;x[1]=old_high;old=w[0];old_high=w[1];w[0]=1;w[1]=0x7e;
        assert(lie_q8_reference_row(&v,0,&expected,&l1)==LIE_Q8_REFERENCE_NONFINITE);++defects;
        w[0]=old;w[1]=old_high;
        lie_q8_reference_view bad=v;--bad.weight_bytes;
        assert(!lie_q8_reference_geometry(&bad));++defects;
        bad=v;--bad.input_bytes;assert(!lie_q8_reference_geometry(&bad));++defects;
        bad=v;bad.input_stride_blocks=k/32-1;assert(!lie_q8_reference_geometry(&bad));++defects;
        bad=v;++bad.k;assert(!lie_q8_reference_geometry(&bad));++defects;
        bad=v;bad.m=0;assert(!lie_q8_reference_geometry(&bad));++defects;
        free(other);free(out);free(x);free(w);
    }
    assert(cases==45 && checked==92955 && defects==243);
    printf("{\"passed\":true,\"GPU_used\":false,\"model_inference\":false,"
           "\"fixtures\":%zu,\"full_FP64_output_rows_checked\":%zu,"
           "\"rejected_defects\":%zu,\"GPU_parent_bit_parity_qualified\":false}\n",
           cases,checked,defects);
    return 0;
}
