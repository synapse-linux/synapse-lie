/* SPDX-License-Identifier: MIT */
#include "lie/qwen_stage.h"
#include <limits.h>
static bool multiply(size_t a,size_t b,size_t *out) {
    if(b&&a>SIZE_MAX/b)return false;
    *out=a*b;return true;
}
static bool grid(size_t work,size_t per_block,uint32_t *out) {
    const size_t blocks=work/per_block+(work%per_block!=0);
    if(blocks>UINT32_MAX)return false;
    *out=(uint32_t)blocks;return true;
}
bool lie_qwen_q8_stage_plan_make(size_t rows,size_t k,lie_qwen_q8_stage_plan *out) {
    if(!out||!k||k%32||rows>SIZE_MAX-127)return false;
    size_t elements,blocks,padded=(rows+127)/128*128,tiles;
    lie_qwen_q8_stage_plan p={0};
    if(!multiply(rows,k,&elements)||!multiply(rows,k/32,&blocks)||
       !multiply(padded/LIE_QWEN_Q8_TILE_TOKENS,k/32,&tiles)||
       !multiply(tiles,LIE_QWEN_Q8_TILE_BYTES,&p.bytes))return false;
    p.vector4=elements>=4096;
    if(!grid(blocks,p.vector4?32:8,&p.quant_blocks)||
       !grid(elements/4,256,&p.swiglu_blocks))return false;
    *out=p;return true;
}
