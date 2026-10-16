/* SPDX-License-Identifier: MIT */
#include "lie/qwen_f16_projection.h"
#include <limits.h>
bool lie_qwen_f16_projection_plan_make(lie_qwen_f16_projection_kind kind,
    size_t n,size_t m,size_t k,lie_qwen_f16_projection_plan *out) {
    if(!out||!n||!m||!k||k%32||n>INT_MAX||m>INT_MAX||k>INT_MAX||
       n>SIZE_MAX/m/sizeof(float))return false;
    lie_qwen_f16_projection_plan p={0};p.threads=256;
    size_t bm=128,bn=128;
    switch(kind) {
    case LIE_QWEN_F16_DENSE_Q8:
        if(n<96){p.route=LIE_QWEN_F16_SHORT;bn=64;}
        else if(m<=512){p.route=LIE_QWEN_F16_NARROW;bm=64;}
        else {bm=256;p.route=LIE_QWEN_F16_WIDE;
            if(n>=1024&&m==10240&&k==320)p.route=LIE_QWEN_F16_HC_UP;
            else if(n>=1024&&(((m==16384||m==13312)&&k==2560)||
                 (m==2560&&k==6144)))p.route=LIE_QWEN_F16_EIGHT_ROWS;
        }break;
    case LIE_QWEN_F16_DENSE_HALF:
        bm=64;
        if(n>=96&&m==320&&k==10240)p.route=LIE_QWEN_F16_HALF_HC_DOWN;
        else if(n>=96&&m==10240&&k==320){p.route=LIE_QWEN_F16_HALF_HC_UP;bm=128;}
        else {p.route=LIE_QWEN_F16_HALF;bn=64;}
        break;
    case LIE_QWEN_F16_ATTENTION:
        if(n<1024||m!=13312||k!=2560)return false;
        p.route=LIE_QWEN_F16_STACKED_QKV;bm=256;break;
    case LIE_QWEN_F16_HC_MIX_Q8:
    case LIE_QWEN_F16_HC_MIX_RAW:
    case LIE_QWEN_F16_HC_MIX_RAW_Q8:
        if(n<96||m!=10240||k!=320)return false;
        bm=256;p.inject_parts=3;p.inject_threads=256;
        if(kind==LIE_QWEN_F16_HC_MIX_Q8)p.route=LIE_QWEN_F16_MIX_Q8;
        else {p.threads=512;p.route=kind==LIE_QWEN_F16_HC_MIX_RAW?
            LIE_QWEN_F16_MIX_RAW:LIE_QWEN_F16_MIX_RAW_Q8;}break;
    case LIE_QWEN_F16_SSM:
        if(n<1024||m!=16384||k!=2560)return false;
        p.route=LIE_QWEN_F16_CONV;bm=256;p.boundary_grid_x=40;
        p.boundary_grid_y=(uint32_t)(n/32+(n%32!=0));break;
    default:return false;
    }
    p.grid_x=(uint32_t)(n/bn+(n%bn!=0));
    p.grid_y=(uint32_t)(m/bm+(m%bm!=0));
    *out=p;return true;
}
