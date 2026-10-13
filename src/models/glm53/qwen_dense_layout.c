/* SPDX-License-Identifier: MIT */
#include "qwen_dense_internal.h"
#include <stdio.h>
#ifndef LIE_GLM53_Q8_DENSE_I8_BK4
#define LIE_GLM53_Q8_DENSE_I8_BK4 0
#endif
lie_status lie_glm53_dense_plan_make(uint32_t k,uint32_t m,uint32_t n,
    lie_glm53_dense_plan *out,lie_error *e) {
    if(!out || !k || k>16384 || k%32 || !m || m>154880 || m%4 || !n || n>4096) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid Flash Q8 dense geometry");
        return LIE_INVALID;
    }
    lie_glm53_dense_plan p={0};p.columns=k;p.rows=m;p.tokens=n;
    /* Kyojin's per-shape GEMM policy motivates a bounded original-Q8 trial:
     * reuse the existing F16 numerical body for the actual wide Flash
     * projection. Other shapes retain their previously selected path. */
    const uint32_t f16=m>=2048 && (k<=2560 ||
        (LIE_GLM53_Q8_WIDE_F16 && n>=96 && k==16384 && m==4096));
    const uint32_t bk4=LIE_GLM53_Q8_DENSE_I8_BK4 && n>=96 &&
        ((k==4096 && m==8192) || (k==8192 && m==4096));
    p.mode=f16?LIE_GLM53_DENSE_F16:bk4?LIE_GLM53_DENSE_I8_BK4:LIE_GLM53_DENSE_I8;
    p.input_bytes=(size_t)n*k*4;p.output_bytes=(size_t)n*m*4;
    p.weight_bytes=(size_t)m*(k/32)*34;
    p.scratch_bytes=p.mode==LIE_GLM53_DENSE_F16?(size_t)n*k*2:
        (size_t)((n+15)/16)*(k/32)*576;
    p.scratch_bytes=(p.scratch_bytes+255u)&~(size_t)255u;
    *out=p;return LIE_OK;
}
lie_status lie_glm53_q8_recon_plan_make(uint32_t k,uint32_t m,uint32_t n,
    lie_glm53_q8_recon_plan *out,lie_error *e) {
    if(!out || n<1024 || n>4096 ||
       !((k==4096 && m==8192) || (k==8192 && m==4096))) {
        if(e)snprintf(e->message,sizeof(e->message),
            "Invalid original-Q8 reconstruction geometry");
        return LIE_INVALID;
    }
    lie_glm53_q8_recon_plan p={0};
    p.columns=k;p.rows=m;p.tokens=n;
    /* Kyojin's ROCm prefill GEMM avoids an unfavorable power-of-two input
     * row pitch with 64 extra F16 elements. Fuse this into F32 narrowing. */
    p.input_pitch=k+64;
    p.input_bytes=(size_t)n*k*4;
    p.output_bytes=(size_t)n*m*4;
    p.weight_bytes=(size_t)m*(k/32)*34;
    p.weights_offset=0;
    p.input_offset=(size_t)m*k*2;
    p.output_offset=p.input_offset+(size_t)n*p.input_pitch*2;
    p.workspace_bytes=p.output_offset+(size_t)n*m*2;
    *out=p;return LIE_OK;
}
