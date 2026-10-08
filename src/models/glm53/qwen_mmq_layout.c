/* SPDX-License-Identifier: MIT */
#include "qwen_mmq_internal.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>

static lie_status fail(lie_error *e, lie_status status, const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}
static size_t aligned(size_t n) {return (n+255u)&~(size_t)255u;}
static size_t reserve(size_t *cursor,size_t bytes) {
    size_t start=aligned(*cursor);*cursor=start+bytes;return start;
}
lie_status lie_glm53_mmq_plan_make(uint32_t type,uint32_t k,uint32_t m,
    uint32_t tokens,uint32_t experts,uint32_t slots,uint32_t unique_inputs,
    uint32_t tile_columns,lie_glm53_mmq_plan *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing GLM matrix workspace plan output");
    uint32_t block,block_bytes;
    switch(type) {
    case 8:block=32;block_bytes=34;break;
    case 10:block=256;block_bytes=84;break;
    case 12:block=256;block_bytes=144;break;
    case 16:block=256;block_bytes=66;break;
    default:return fail(e,LIE_UNSUPPORTED,"Unsupported GLM matrix weight format");
    }
    if(!k || k>16384 || k%256 || !m || m>154880 || !tokens || tokens>2048 ||
       !experts || experts>288 || !slots || slots>8 || slots>experts ||
       unique_inputs>1 || (experts==1 && unique_inputs) ||
       (tile_columns && tile_columns!=16 && tile_columns!=32 &&
        tile_columns!=64 && tile_columns!=80))
        return fail(e,LIE_INVALID,"Invalid GLM matrix workspace geometry");
    uint32_t assignments=tokens*slots;
    uint32_t input_rows=unique_inputs?assignments:tokens;
    uint64_t weight_blocks=(uint64_t)m*(k/block)*experts;
    uint64_t input_bytes=(uint64_t)k*input_rows*4u;
    uint64_t output_bytes=(uint64_t)m*assignments*4u;
    uint64_t weight_bytes=weight_blocks*block_bytes;
    uint64_t packed_bytes=(uint64_t)assignments*(k/128)*144u+80u*144u;
    if(weight_blocks>INT_MAX || input_bytes>UINT64_C(2147483648) ||
       output_bytes>UINT64_C(2147483648) || packed_bytes>UINT64_C(2147483648) ||
       weight_bytes>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"GLM matrix workspace exceeds bounded indexing");
    uint32_t average=(assignments+experts-1)/experts;
    if(!tile_columns)tile_columns=average<=16?16:average<=32?32:average<=64?64:80;
    lie_glm53_mmq_plan p={0};
    p.type=type;p.columns=k;p.rows=m;p.tokens=tokens;p.experts=experts;
    p.slots=slots;p.unique_inputs=unique_inputs;p.tile_columns=tile_columns;
    p.assignments=assignments;p.input_rows=input_rows;
    p.input_bytes=(size_t)input_bytes;p.output_bytes=(size_t)output_bytes;
    p.weight_bytes=(size_t)weight_bytes;p.packed_bytes=(size_t)packed_bytes;
    size_t cursor=p.packed_bytes;
    if(experts>1) {
        p.id_blocks=(assignments+255)/256;
        p.ids_src_offset=reserve(&cursor,(size_t)assignments*4);
        p.ids_dst_offset=reserve(&cursor,(size_t)assignments*4);
        p.bounds_offset=reserve(&cursor,(size_t)(experts+1)*4);
        p.ranks_offset=reserve(&cursor,(size_t)assignments*4);
        p.counts_offset=reserve(&cursor,(size_t)p.id_blocks*(experts+1)*4);
    }
    p.scratch_bytes=aligned(cursor);
    if(p.scratch_bytes>UINT64_C(2147483648))
        return fail(e,LIE_RESOURCE_LIMIT,"GLM matrix workspace exceeds buffer limit");
    *out=p;return LIE_OK;
}
