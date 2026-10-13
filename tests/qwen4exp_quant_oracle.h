/* SPDX-License-Identifier: MIT */
/* Small numerical fixtures only; this is not a CPU model forward. */
#ifndef LIE_TEST_QWEN4EXP_QUANT_ORACLE_H
#define LIE_TEST_QWEN4EXP_QUANT_ORACLE_H
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "../kernels/cuda/qwen4exp_iq2xxs_grid.cuh"

static float oracle_half(const uint8_t *p) {
    const unsigned bits=(unsigned)p[0]|(unsigned)p[1]<<8u;
    const unsigned e=(bits>>10u)&31u,m=bits&1023u;
    const float magnitude=e?ldexpf((float)(1024u+m),(int)e-25):ldexpf((float)m,-24);
    return bits&32768u?-magnitude:magnitude;
}
static float oracle_bf16(uint16_t bits) {
    const uint32_t wide=(uint32_t)bits<<16u;
    float result;memcpy(&result,&wide,sizeof(result));return result;
}
static uint16_t oracle_bf16_bits(float value) {
    uint32_t bits;memcpy(&bits,&value,sizeof(bits));
    bits+=UINT32_C(0x7fff)+((bits>>16u)&1u);return (uint16_t)(bits>>16u);
}
static void oracle_quant(const uint8_t *row,uint32_t k,int iq2,
                         float *q,float *s,float *b) {
    const uint8_t *block=row+(size_t)(k/256u)*(iq2?66u:84u);
    const uint32_t local=k%256u;
    if(iq2) {
        const uint8_t *group=block+2u+(local/32u)*8u;
        const uint32_t aux=(uint32_t)group[4]|(uint32_t)group[5]<<8u|
            (uint32_t)group[6]<<16u|(uint32_t)group[7]<<24u;
        const unsigned sub=local%32u/8u,lane=local%8u;
        const unsigned sign7=(aux>>(sub*7u))&127u;
        unsigned parity=0;
        for(unsigned bit=0;bit<7u;++bit)parity^=(sign7>>bit)&1u;
        const unsigned signs=sign7|(parity<<7u);
        const unsigned mag=(unsigned)(lie_qwen4exp_iq2xxs_grid[group[sub]]>>(lane*8u))&255u;
        *q=(signs>>lane)&1u?-(float)mag:(float)mag;
        *s=oracle_half(block)*((float)(aux>>28u)+.5f)*.25f;*b=0.f;
    } else {
        const unsigned g=local/16u,scale=block[g];
        const unsigned packed=block[16u+(local/128u)*32u+(g%2u)*16u+local%16u];
        *q=(float)((packed>>((g%8u/2u)*2u))&3u);
        *s=oracle_half(block+80u)*(float)(scale&15u);
        *b=-oracle_half(block+82u)*(float)(scale>>4u);
    }
}
static inline float oracle_projection(const uint16_t *x,const uint8_t *row,
                               uint32_t k,int iq2,int decode) {
    float total=0.f;
    if(decode) {
        const unsigned gs=iq2?32u:16u;
        for(unsigned group=0;group<k;group+=gs) {
            float dot=0.f,sum=0.f,q,s=0.f,b=0.f;
            for(unsigned i=group;i<group+gs&&i<k;++i) {
                oracle_quant(row,i,iq2,&q,&s,&b);
                const float a=oracle_bf16(x[i]);dot=fmaf(a,q,dot);sum+=a;
            }
            total=fmaf(dot,s,total);
            if(!iq2)total=fmaf(sum,b,total);
        }
    } else for(unsigned i=0;i<k;++i) {
        float q,s,b;oracle_quant(row,i,iq2,&q,&s,&b);
        const float weight=oracle_bf16(oracle_bf16_bits(fmaf(q,s,b)));
        total=fmaf(oracle_bf16(x[i]),weight,total);
    }
    return total;
}
#endif
