/* SPDX-License-Identifier: MIT */
/* Independent literal half/Q8 decoding for synthetic data, never model forward. */
#include "attention-fixed-shape-data.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

static double half_value(uint16_t bits) {
    const unsigned exponent=(bits>>10)&31u, fraction=bits&1023u;
    assert(exponent!=31);
    const double value=exponent ? ldexp(1024.0+fraction,(int)exponent-25)
                                : ldexp((double)fraction,-24);
    return bits&0x8000u ? -value : value;
}
static double literal_dot(const uint8_t *weights,const uint16_t *input,
                            unsigned row,unsigned token) {
    double sum=0;
    for(unsigned k=0;k<2560;++k) {
        const uint8_t *block=weights+((size_t)row*80+k/32)*34;
        const uint16_t scale=(uint16_t)(block[0]|(uint16_t)block[1]<<8);
        const int code=block[2+k%32]>=128 ? (int)block[2+k%32]-256 : block[2+k%32];
        const double product=half_value(scale)*code*half_value(input[(size_t)token*2560+k]);
        assert((double)(float)product==product);
        sum+=product;
        assert((double)(float)sum==sum);
    }
    return sum;
}
int main(void) {
    const size_t wbytes=(size_t)13312*80*34, xwords=129u*2560;
    uint8_t *w=(uint8_t *)malloc(wbytes+128);
    uint16_t *x=(uint16_t *)malloc((xwords+32)*sizeof(uint16_t));
    assert(w&&x);
    memset(w,0x5a,wbytes+128);
    for(size_t i=0;i<xwords+32;++i)x[i]=0x3555;
    const unsigned rows[]={0,255,256,511,12287,12288,12799,12800,13311};
    const unsigned tokens[]={0,1,31,32,127,128};
    unsigned references=0,changed=0;
    bool codes[256]={false}, scales[8]={false}, zeros=false, inputs[11]={false};
    for(unsigned wb=0;wb<3;++wb) {
        assert(lie_aq_fill_weights(w+64,wbytes,wb));
        for(unsigned i=0;i<64;++i)assert(w[i]==0x5a&&w[wbytes+64+i]==0x5a);
        for(unsigned row=0;row<256;++row)for(unsigned block=0;block<80;++block) {
            const uint8_t *q=w+64+((size_t)row*80+block)*34;
            const unsigned word=q[0]|(unsigned)q[1]<<8;
            if(!word)zeros=true;
            else {
                const unsigned exponent=((word>>10)&31u)-2;
                assert(exponent<4);scales[exponent+(word&0x8000u?4:0)]=true;
            }
            for(unsigned c=0;c<32;++c)codes[q[2+c]]=true;
        }
        for(unsigned xb=0;xb<3;++xb) {
            assert(lie_aq_fill_input(x+16,xwords,129,xb));
            for(unsigned i=0;i<16;++i)assert(x[i]==0x3555&&x[xwords+16+i]==0x3555);
            for(size_t i=0;i<xwords;++i) {
                const double value=half_value(x[i+16])*64;
                assert(value>=-5&&value<=5&&value==(int)value);
                inputs[(int)value+5]=true;
            }
            for(unsigned ri=0;ri<sizeof(rows)/sizeof(rows[0]);++ri)
                for(unsigned ti=0;ti<sizeof(tokens)/sizeof(tokens[0]);++ti) {
                    int32_t numerator=0;
                    assert(lie_aq_raw_numerator(wb,xb,rows[ri],tokens[ti],&numerator));
                    assert(numerator>=-13107200&&numerator<=13107200);
                    const double exact=literal_dot(w+64,x+16,rows[ri],tokens[ti]);
                    assert(exact==(double)numerator/524288.0);
                    ++references;
                    int32_t other=0;
                    assert(lie_aq_raw_numerator(wb,(xb+1)%3,rows[ri],tokens[ti],&other));
                    changed+=other!=numerator;
                }
        }
    }
    for(unsigned i=0;i<256;++i)assert(codes[i]);
    for(unsigned i=0;i<8;++i)assert(scales[i]);
    for(unsigned i=0;i<11;++i)assert(inputs[i]);
    assert(zeros&&references==486&&changed>400);
    for(unsigned bank=0;bank<3;++bank) {
        unsigned positive=0,negative=0,different=0;
        for(unsigned c=0;c<256;++c) {
            const float a=lie_aq_gamma(bank,c,false),b=lie_aq_gamma(bank,c,true);
            assert(isfinite(a)&&isfinite(b));positive+=a>0;negative+=a<0;different+=a!=b;
        }
        assert(positive&&negative&&different>200);
        bool seen[33]={false};
        for(unsigned pair=0;pair<32;++pair) {
            const float f=lie_aq_frequency(bank,pair);
            const unsigned index=(unsigned)(f*2048);
            assert(index>=1&&index<=32&&!seen[index]);seen[index]=true;
            const double angle=270336.0*f;
            assert((double)(float)angle==angle);
        }
    }
    const uint8_t blank[4]={1,2,3,4};uint8_t tiny[4];memcpy(tiny,blank,4);
    assert(!lie_aq_fill_weights(tiny,wbytes-1,0)&&!memcmp(tiny,blank,4));
    assert(!lie_aq_fill_weights(tiny,wbytes,3)&&!memcmp(tiny,blank,4));
    assert(!lie_aq_fill_weights(NULL,wbytes,0));
    uint16_t short_x[2]={123,456};
    assert(!lie_aq_fill_input(short_x,1,129,0)&&short_x[0]==123&&short_x[1]==456);
    assert(!lie_aq_fill_input(short_x,0,0,0));
    assert(!lie_aq_fill_input(short_x,xwords,129,3));
    assert(!lie_aq_fill_input(NULL,xwords,129,0));
    int32_t result=1234567;
    assert(!lie_aq_raw_numerator(3,0,0,0,&result)&&result==1234567);
    assert(!lie_aq_raw_numerator(0,3,0,0,&result)&&result==1234567);
    assert(!lie_aq_raw_numerator(0,0,13312,0,&result)&&result==1234567);
    assert(!lie_aq_raw_numerator(0,0,0,8192,&result)&&result==1234567);
    assert(!lie_aq_raw_numerator(0,0,0,0,NULL));
    free(w);free(x);
    printf("{\"passed\":true,\"synthetic_host_fixture\":true,\"GPU_used\":false,"
        "\"model_inference\":false,\"full_weight_banks\":3,\"weight_codes_covered\":256,"
        "\"signed_scale_classes\":8,\"input_values\":11,"
        "\"independent_literal_dots\":%u,\"changed_input_witnesses\":%u}\n",references,changed);
    return 0;
}
