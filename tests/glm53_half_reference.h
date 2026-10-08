/* SPDX-License-Identifier: MIT */
/* First-party binary16 operator fixture, not production model arithmetic.
 * Finite F32 values use round-to-nearest-even, including the interval above
 * half of the minimum subnormal. NaNs remain NaNs; GPU payload parity is not
 * inferred from this CPU representation. */
#ifndef GLM53_HALF_TEST_REFERENCE_H
#define GLM53_HALF_TEST_REFERENCE_H
#include <math.h>
#include <stdint.h>
#include <string.h>
static uint16_t half_encode(float f) {
    uint32_t u;memcpy(&u,&f,4);
    unsigned sign=u>>31,e=(u>>23)&255,m=u&8388607;
    if(e==255)return (uint16_t)((sign<<15)|31744|(m?(512|(m>>13)):0));
    if(e>=143)return (uint16_t)((sign<<15)|31744);
    if(e<102)return (uint16_t)(sign<<15);
    if(e<113) {
        m|=8388608;unsigned shift=126-e,low=m&((1u<<shift)-1),out=m>>shift;
        unsigned halfway=1u<<(shift-1);
        if(low>halfway || (low==halfway && (out&1)))++out;
        return (uint16_t)((sign<<15)|out);
    }
    unsigned out=((e-112)<<10)|(m>>13),low=m&8191;
    if(low>4096 || (low==4096 && (out&1)))++out;
    return (uint16_t)((sign<<15)|out);
}
static double half_decode(uint16_t u) {
    unsigned e=(u>>10)&31,m=u&1023;
    double v=e==31?(m?NAN:INFINITY):
        e?ldexp(1+m/1024.0,(int)e-15):ldexp(m/1024.0,-14);
    return u>>15?-v:v;
}
#endif
