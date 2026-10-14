/* SPDX-License-Identifier: MIT */
/* Synthetic operator references only, not a CPU model forward.
 * CPU enumeration does not use GPU rank/scatter helpers.
 * Affine dots are conditional on supplied packed activations: they do not
 * independently validate the activation quantizer or original-model quality. */
#ifndef GLM53_MMQ_TEST_REFERENCE_H
#define GLM53_MMQ_TEST_REFERENCE_H
#include "../src/models/glm53/qwen_mmq_internal.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static unsigned mmq_test_u16(const unsigned char *p) {
    return p[0]+256u*p[1];
}
static double mmq_test_half(unsigned bits) {
    unsigned e=(bits>>10)&31,f=bits&1023;
    double x=e==31?(f?NAN:INFINITY):
        e?ldexp(1+f/1024.0,(int)e-15):ldexp(f/1024.0,-14);
    return bits&32768?-x:x;
}
/* Independent binary16 round-to-nearest-even value, including subnormal
 * ties and overflow. No production HIP conversion helper is used. */
static double mmq_test_half_round(double x) {
    if (!isfinite(x) || x==0) return x;
    int exponent=0;
    double magnitude=fabs(x);
    frexp(magnitude,&exponent);
    double quantum=ldexp(1.0,exponent<=-14?-24:exponent-11);
    double units=magnitude/quantum,integer=floor(units);
    double fraction=units-integer;
    if (fraction>0.5 || (fraction==0.5 && fmod(integer,2)!=0)) integer+=1;
    double rounded=integer*quantum;
    return copysign(rounded>=65536?INFINITY:rounded,x);
}
static int mmq_test_code(const unsigned char *block,unsigned i) {
    unsigned q=block[16+i];
    return q>127?(int)q-256:(int)q;
}
static unsigned mmq_test_q2(const unsigned char *w,unsigned i) {
    unsigned within=i%128,group=within/16;
    unsigned at=(i/128)*32+(group%2)*16+within%16;
    return (w[16+at]>>(2*(group/2)))&3;
}
static void mmq_test_q4_scale(const unsigned char *w,unsigned group,
    unsigned *scale,unsigned *minimum) {
    unsigned g=group%4;
    if (group<4) {
        *scale=w[4+g]&63;*minimum=w[8+g]&63;
    } else {
        *scale=(w[12+g]&15)+16*(w[4+g]>>6);
        *minimum=(w[12+g]>>4)+16*(w[8+g]>>6);
    }
}
/* Q2 D2S6 keeps original half sums for the first96 values of each128
 * block; its final32 use integer code sums times d64. Q4 DS4 keeps each
 * original half sum32. Weight-scale/min products also round to binary16.
 * A naive dequantized-weight dot quantized-x would omit both contracts. */
static double mmq_test_affine_dot(const unsigned char *row,unsigned type,
    unsigned k,const unsigned char *packed,unsigned packed_row,unsigned rows) {
    double result=0;
    unsigned group_size=type==10?16:32;
    for (unsigned base=0;base<k;base+=group_size) {
        unsigned local=base%128,within=base%256;
        const unsigned char *a=packed+((size_t)(base/128)*rows+packed_row)*144;
        const unsigned char *w=row+(base/256)*(type==10?84u:144u);
        unsigned scale,minimum;
        double da,sa,dw,mw;
        int dot=0,code_sum=0;
        if (type==10) {
            unsigned sm=w[within/16];scale=sm&15;minimum=sm>>4;
            dw=mmq_test_half_round(mmq_test_half(mmq_test_u16(w+80))*scale);
            mw=mmq_test_half_round(mmq_test_half(mmq_test_u16(w+82))*minimum);
            da=mmq_test_half(mmq_test_u16(a+2*(local/64)));
            sa=local<96?mmq_test_half(mmq_test_u16(a+2*(2+local/16))):0;
        } else {
            mmq_test_q4_scale(w,within/32,&scale,&minimum);
            dw=mmq_test_half_round(mmq_test_half(mmq_test_u16(w))*scale);
            mw=mmq_test_half_round(mmq_test_half(mmq_test_u16(w+2))*minimum);
            da=mmq_test_half(mmq_test_u16(a+4*(local/32)));
            sa=mmq_test_half(mmq_test_u16(a+4*(local/32)+2));
        }
        for (unsigned i=0;i<group_size;++i) {
            unsigned at=within+i,quant;
            if (type==10) quant=mmq_test_q2(w,at);
            else {
                unsigned q=w[16+(at/64)*32+at%32];
                quant=(at/32)%2?q>>4:q&15;
            }
            int qx=mmq_test_code(a,local+i);
            dot+=(int)quant*qx;code_sum+=qx;
        }
        result+=dw*da*dot;
        result-=type==10 && local>=96?mw*da*code_sum:mw*sa;
    }
    return result;
}
/* Stable global enumeration; block-local ranks and prefix counts are computed
 * separately, without emulating warp ballots/atomics. All padding has the
 * fixture's unchanged0xa5 sentinel, matching only explicitly written fields. */
static int mmq_test_routes(const lie_glm53_mmq_routes *p,const int32_t *ids,
    int unique,unsigned char *data,int32_t *inverse) {
    unsigned *totals=calloc((size_t)p->experts+1,sizeof(*totals));
    unsigned *local=calloc((size_t)p->experts+1,sizeof(*local));
    unsigned *cursor=calloc((size_t)p->experts,sizeof(*cursor));
    if (!totals || !local || !cursor) {
        free(totals);free(local);free(cursor);return 0;
    }
    memset(data,0xa5,p->bytes);
    int32_t *src=(int32_t *)(data+p->ids_src_offset);
    int32_t *dst=(int32_t *)(data+p->ids_dst_offset);
    int32_t *bounds=(int32_t *)(data+p->bounds_offset);
    int32_t *rank=(int32_t *)(data+p->ranks_offset);
    int32_t *counts=(int32_t *)(data+p->counts_offset);
    memset(src,0,p->assignments*4u);memset(dst,0,p->assignments*4u);
    if (inverse) for (unsigned i=0;i<p->assignments;++i) inverse[i]=-1;
    for (unsigned block=0;block<p->id_blocks;++block) {
        memset(local,0,((size_t)p->experts+1)*sizeof(*local));
        for (unsigned e=0;e<=p->experts;++e)
            counts[(size_t)block*(p->experts+1)+e]=(int32_t)totals[e];
        unsigned end=(block+1)*256u;
        if (end>p->assignments) end=p->assignments;
        for (unsigned i=block*256u;i<end;++i) {
            int32_t e=ids[i];rank[i]=-1;
            if (e>=0 && (unsigned)e<p->experts) rank[i]=(int32_t)local[e]++;
            else if (e<0) ++local[p->experts];
        }
        for (unsigned e=0;e<=p->experts;++e) totals[e]+=local[e];
    }
    unsigned next=totals[p->experts];
    for (unsigned e=0;e<p->experts;++e) {
        bounds[e]=(int32_t)next;cursor[e]=next;next+=totals[e];
    }
    bounds[p->experts]=(int32_t)next;
    for (unsigned i=0;i<p->assignments;++i) {
        int32_t e=ids[i];
        if (e<0 || (unsigned)e>=p->experts) continue;
        unsigned at=cursor[e]++;
        src[at]=(int32_t)(unique?i:i/p->slots);dst[at]=(int32_t)i;
        if (inverse) inverse[i]=(int32_t)at;
    }
    free(totals);free(local);free(cursor);return 1;
}
#endif
