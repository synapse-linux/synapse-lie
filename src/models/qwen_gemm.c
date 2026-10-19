/* SPDX-License-Identifier: MIT */
#include "lie/qwen_gemm.h"
#include <limits.h>
static bool grid(size_t n,size_t tile,uint32_t *out) {
    const size_t count=n/tile+(n%tile!=0);
    if(count>UINT32_MAX)return false;
    *out=(uint32_t)count;return true;
}
bool lie_qwen_q8_gemm_plan_make(lie_qwen_q8_gemm_operation operation,
    size_t batch,size_t m,size_t k,lie_qwen_q8_gemm_plan *out) {
    if(!out||!batch||!m||!k||k%32||m>INT_MAX||k>INT_MAX||
       batch>SIZE_MAX/m/sizeof(float))return false;
    lie_qwen_q8_gemm_plan p={0};
    size_t bm=128,bn=128;
    switch(operation) {
    case LIE_QWEN_Q8_GEMM:
        if(batch>=1024&&m==2560&&k==6144)p.route=LIE_QWEN_Q8_WAVE64;
        else if(batch>=96&&m<=512){p.route=LIE_QWEN_Q8_NARROW;bm=64;}
        else if(batch>=96)p.route=LIE_QWEN_Q8_WIDE;
        else {p.route=LIE_QWEN_Q8_SHORT;bn=64;}
        break;
    case LIE_QWEN_Q8_HC_DOWN:
        if(batch<96||batch>UINT32_MAX||m!=320||k!=10240)return false;
        p.route=LIE_QWEN_Q8_NARROW;bm=64;
        break;
    case LIE_QWEN_Q8_SHARED_PAIR:
        if(batch<96||batch>UINT32_MAX||m!=640||k!=2560)return false;
        p.route=LIE_QWEN_Q8_PAIR;bm=64;
        break;
    default:return false;
    }
    if(!grid(batch,bn,&p.grid_x)||!grid(m,bm,&p.grid_y))return false;
    *out=p;return true;
}
