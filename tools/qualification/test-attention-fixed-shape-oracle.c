/* SPDX-License-Identifier: MIT */
#include "attention-fixed-shape-oracle.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    int32_t raw[256];float gamma[256],freq[32];
    for(unsigned i=0;i<256;++i){raw[i]=524288;gamma[i]=1.0f;}
    for(unsigned i=0;i<32;++i)freq[i]=(float)(i+1)/2048;
    lie_aq_reference_rope none={0};lie_aq_reference_head out;
    unsigned heads=0,values=0,wrong_arrays=0;
    for(unsigned head=0;head<52;++head) {
        assert(lie_aq_reference_epilogue(raw,head,0,gamma,3.0f,10000.0f,none,&out));
        assert(out.head==(head<48 ? head/2 : head%2) && out.physical_row==0);
        const unsigned role=head<48 ? (head%2 ? 1:0) : head<50 ? 2:3;
        assert(out.role==role);
        for(unsigned i=0;i<256;++i) {
            assert(out.values[i]==((role==0||role==2)?0.5:1.0));++values;
        }
        float actual[256];uint16_t packed[256];lie_aq_reference_errors errors;
        for(unsigned i=0;i<256;++i) {
            actual[i]=(float)out.values[i];packed[i]=(role==0||role==2)?0x3800:0x3c00;
        }
        assert(lie_aq_reference_match(actual,256,false,&out,0,0,&errors));
        assert(errors.compared==256 && !errors.mismatches && !errors.maximum_absolute_error);
        assert(lie_aq_reference_match(packed,256,true,&out,0,0,&errors));
        if(head==0 || head==1 || head==48 || head==50)for(unsigned i=0;i<256;++i) {
            actual[i]+=1;
            assert(!lie_aq_reference_match(actual,256,false,&out,0,0,&errors));
            assert(errors.compared==256 && errors.mismatches==1);++wrong_arrays;
            actual[i]=(float)out.values[i];packed[i]^=1;
            assert(!lie_aq_reference_match(packed,256,true,&out,0,0,&errors));
            assert(errors.compared==256 && errors.mismatches==1);++wrong_arrays;packed[i]^=1;
        }
        actual[255]=NAN;
        assert(!lie_aq_reference_match(actual,256,false,&out,0,0,&errors));
        assert(errors.compared==256 && errors.mismatches==1 && isinf(errors.maximum_absolute_error));
        assert(!lie_aq_reference_match(actual,255,false,&out,0,0,&errors));
        assert(!lie_aq_reference_match(actual,256,false,&out,-1,0,&errors));
        assert(!lie_aq_reference_match(actual,256,false,&out,0,NAN,&errors));
        ++heads;
    }
    const unsigned axis[32]={0,1,2,0,1,2,0,1,2,0,1,2,0,1,2,0,
                            1,2,0,1,2,0,1,2,0,1,2,0,1,2,0,1};
    const int32_t positions[6]={-7,11,23,101,-203,307};
    lie_qwen_device_rope dr=lie_qwen_device_rope_default();
    dr.positions=positions;dr.prefix_length=2;dr.delta=-19;
    dr.lie_frequencies=freq;dr.lie_attention=1.25f;dr.lie_rotary_dim=64;
    lie_aq_reference_rope rr={&dr,6,32};assert(lie_aq_reference_rope_valid(rr));
    const uint32_t physicals[]={0,1,2,262144,270335};
    unsigned rotations=0;
    for(unsigned j=0;j<5;++j) {
        const uint32_t physical=physicals[j];
        assert(lie_aq_reference_epilogue(raw,48,physical,gamma,3,10000,rr,&out));
        for(unsigned pair=0;pair<32;++pair) {
            const double position=j<2 ? positions[j*3+axis[pair]] : (double)physical-19;
            assert(lie_aq_reference_position(rr,physical,pair)==position);
            const double angle=position*(pair+1)/2048.0;
            assert(fabs(out.values[pair]-0.625*(cos(angle)-sin(angle)))<1e-14);
            assert(fabs(out.values[pair+32]-0.625*(sin(angle)+cos(angle)))<1e-14);
            ++rotations;
        }
        for(unsigned c=64;c<256;++c)assert(out.values[c]==0.5);
    }
    /* A custom table with a different rotary width falls back to theta,
     * but the production contract still applies its attention multiplier. */
    dr.lie_rotary_dim=32;
    assert(lie_aq_reference_epilogue(raw,0,2,gamma,3,1,rr,&out));
    for(unsigned pair=0;pair<32;++pair) {
        assert(fabs(out.values[pair]-0.625*(cos(-17.0)-sin(-17.0)))<1e-14);
        assert(fabs(out.values[pair+32]-0.625*(sin(-17.0)+cos(-17.0)))<1e-14);
    }
    /* Asymmetric head: 36 complete -3..3 cycles plus -3,-2,-1,0 give
     * sum-of-squares=1022; eps=1026/256 makes the denominator sqrt(8).
     * This literal witness distinguishes per-column gamma and norm scaling. */
    for(unsigned i=0;i<256;++i) {
        raw[i]=((int32_t)(i%7)-3)*524288;
        gamma[i]=((float)i-128.0f)/64.0f;
    }
    assert(lie_aq_reference_epilogue(raw,46,0,gamma,1026.0f/256,10000,none,&out));
    for(unsigned i=0;i<256;++i) {
        const double expected=((int)(i%7)-3)*((double)i-128)/64/sqrt(8.0);
        assert(fabs(out.values[i]-expected)<2e-15);
    }
    /* Zero norm/gamma, signed raw gates/values, and no-RoPE positions. */
    for(unsigned i=0;i<256;++i){raw[i]=0;gamma[i]=i%2 ? -2.0f:0.0f;}
    assert(lie_aq_reference_epilogue(raw,0,262144,gamma,0.001f,10000,none,&out));
    for(unsigned i=0;i<256;++i)assert(out.values[i]==0.0);
    for(unsigned i=0;i<256;++i)raw[i]=(int32_t)i-128;
    for(unsigned head=1;head<52;head+=50) {
        assert(lie_aq_reference_epilogue(raw,head,262144,NULL,1,1,none,&out));
        for(unsigned i=0;i<256;++i)assert(out.values[i]==((double)i-128)/524288.0);
    }
    lie_aq_reference_head sentinel;memset(&sentinel,0x5a,sizeof(sentinel));
    unsigned char saved[sizeof(sentinel)];memcpy(saved,&sentinel,sizeof(saved));
    unsigned refusals=0;
#define REFUSE(expr) do {assert(!(expr));assert(!memcmp(&sentinel,saved,sizeof(saved)));++refusals;}while(0)
#define CALL() lie_aq_reference_epilogue(raw,0,0,gamma,1,1,rr,&sentinel)
    rr.frequency_words=31;REFUSE(CALL());rr.frequency_words=32;
    rr.position_words=5;REFUSE(CALL());rr.position_words=6;
    freq[31]=NAN;REFUSE(CALL());freq[31]=1;
    dr.lie_attention=INFINITY;REFUSE(CALL());dr.lie_attention=1;
    dr.positions=NULL;REFUSE(CALL());dr.positions=positions;
    raw[255]=13107201;REFUSE(CALL());raw[255]=0;
    gamma[255]=NAN;REFUSE(CALL());gamma[255]=1;
    REFUSE(lie_aq_reference_epilogue(raw,52,0,gamma,1,1,none,&sentinel));
    REFUSE(lie_aq_reference_epilogue(raw,0,270336,gamma,1,1,none,&sentinel));
    REFUSE(lie_aq_reference_epilogue(raw,0,0,NULL,1,1,none,&sentinel));
    REFUSE(lie_aq_reference_epilogue(raw,0,0,gamma,0,1,none,&sentinel));
    REFUSE(lie_aq_reference_epilogue(raw,0,0,gamma,1,NAN,none,&sentinel));
    REFUSE(lie_aq_reference_epilogue(NULL,0,0,gamma,1,1,none,&sentinel));
    assert(!lie_aq_reference_epilogue(raw,0,0,gamma,1,1,none,NULL));++refusals;
    assert(lie_aq_reference_half(1)==ldexp(1.0,-24));
    assert(lie_aq_reference_half(0x8000)==0 && signbit(lie_aq_reference_half(0x8000)));
    assert(isnan(lie_aq_reference_half(0x7c00)) && isnan(lie_aq_reference_half(0xfc01)));
    assert(wrong_arrays==2048);
    printf("{\"passed\":true,\"GPU_used\":false,\"model_inference\":false,\"heads\":%u,\"full_head_values\":%u,\"rotation_pairs\":%u,\"refusals\":%u,\"wrong_full_arrays_rejected\":%u}\n",heads,values,rotations,refusals,wrong_arrays);
    return 0;
}
