/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_SSM_FP64_FORMAT_H
#define LIE_QUAL_SSM_FP64_FORMAT_H
#include "q8-encoded-reference.h"
/* Representation conversion only. No matrix or model operation. Refuse
 * nonfinite/overflow, preserve signed zero, and round ties to even. */
static inline bool lie_qual_f16_round(float x,uint16_t *out) {
    uint32_t bits;memcpy(&bits,&x,sizeof bits);
    uint32_t exponent=(bits>>23)&255u,fraction=bits&0x7fffffu;
    uint16_t sign=(uint16_t)((bits>>16)&0x8000u),value;
    if(!out||exponent==255u)return false;
    int e=(int)exponent-127+15;
    if(e<=0) {
        if(e < -10)value=sign;
        else {
            uint32_t mantissa=fraction|0x800000u,shift=(uint32_t)(14-e);
            uint32_t q=mantissa>>shift,rest=mantissa&((1u<<shift)-1u),half=1u<<(shift-1u);
            q+=(rest>half||(rest==half&&(q&1u)));
            value=(uint16_t)(sign|q);
        }
    } else {
        uint32_t q=fraction>>13,rest=fraction&8191u;
        q+=(rest>4096u||(rest==4096u&&(q&1u)));
        if(q==1024u){q=0;++e;}
        if(e>=31)return false;
        value=(uint16_t)(sign|((uint32_t)e<<10)|q);
    }
    *out=value;return true;
}
#endif
