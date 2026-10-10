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
uint32_t lie_glm53_mmq_prepared_column_grid(const lie_glm53_mmq_plan *p) {
    if(!p || !p->assignments || !p->tile_columns || !p->experts)return 0;
    const uint32_t tiles=(p->assignments+p->tile_columns-1)/p->tile_columns;
    return p->experts>1 && tiles>4?4:tiles;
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
    if(!k || k>16384 || k%256 || !m || m>154880 || !tokens || tokens>4096 ||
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
lie_status lie_glm53_mmq_routes_make(uint32_t t,uint32_t e,uint32_t u,
    lie_glm53_mmq_routes *out,lie_error *error) {
    if(!out || !t || t>4096 || e<2 || e>288 || !u || u>8 || u>e)
        return fail(error,LIE_INVALID,"Invalid GLM prepared expert map geometry");
    lie_glm53_mmq_routes p={0};p.tokens=t;p.experts=e;p.slots=u;
    p.assignments=t*u;p.id_blocks=(p.assignments+255)/256;
    size_t cursor=0;
    p.ids_src_offset=reserve(&cursor,(size_t)p.assignments*4);
    p.ids_dst_offset=reserve(&cursor,(size_t)p.assignments*4);
    p.bounds_offset=reserve(&cursor,(size_t)(e+1)*4);
    p.ranks_offset=reserve(&cursor,(size_t)p.assignments*4);
    p.counts_offset=reserve(&cursor,(size_t)p.id_blocks*(e+1)*4);
    p.bytes=aligned(cursor);*out=p;return LIE_OK;
}
lie_status lie_glm53_mmq_group_make(const lie_glm53_mmq_plan *input,uint32_t count,
    lie_glm53_mmq_group *out,lie_error *e) {
    if(!input || !out || !count || count>LIE_GLM53_MMQ_MAX_PROJECTIONS)
        return fail(e,LIE_INVALID,"Invalid GLM matrix projection group");
    lie_glm53_mmq_group g={0};g.count=count;
    for(uint32_t i=0;i<count;++i) {
        const lie_glm53_mmq_plan *p=&input[i];
        lie_status status=lie_glm53_mmq_plan_make(p->type,p->columns,p->rows,p->tokens,
            p->experts,p->slots,p->unique_inputs,p->tile_columns,&g.plan[i],e);
        if(status!=LIE_OK)return status;
        const lie_glm53_mmq_plan *first=&g.plan[0],*current=&g.plan[i];
        if(current->columns!=first->columns || current->tokens!=first->tokens ||
           current->experts!=first->experts || current->slots!=first->slots ||
           current->unique_inputs!=first->unique_inputs)
            return fail(e,LIE_INVALID,"Incompatible GLM matrix group input geometry");
        g.layout[i]=current->type==12?LIE_GLM53_MMQ_DS4:
            current->type==10?LIE_GLM53_MMQ_D2S6:LIE_GLM53_MMQ_D4;
    }
    uint32_t used=0;
    for(uint32_t first=0;first<count;++first) {
        int seen=0;for(uint32_t j=0;j<first;++j)if(g.layout[j]==g.layout[first])seen=1;
        if(seen)continue;
        ++g.families;
        for(uint32_t i=first;i<count;++i)if(g.layout[i]==g.layout[first])g.order[used++]=i;
    }
    g.scratch_bytes=aligned(g.plan[0].packed_bytes);*out=g;return LIE_OK;
}
lie_status lie_glm53_mmq_heads_make(uint32_t type,uint32_t k,uint32_t m,
    uint32_t heads,uint32_t tokens,uint32_t tile,lie_glm53_mmq_heads_plan *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing Flash per-head matrix plan output");
    if(type!=8)return fail(e,LIE_UNSUPPORTED,"Unsupported Flash per-head matrix format");
    if(!k || k>16384 || k%256 || !m || m>154880 || !heads || heads>64 ||
       !tokens || tokens>4096 || (tile && tile!=16 && tile!=32 && tile!=64 && tile!=80))
        return fail(e,LIE_INVALID,"Invalid Flash per-head matrix geometry");
    const uint32_t padded=(k+511u)/512u*512u;
    const uint64_t input=(uint64_t)tokens*heads*k*4u;
    const uint64_t output=(uint64_t)tokens*heads*m*4u;
    const uint64_t blocks=(uint64_t)heads*m*(k/32);
    const uint64_t packed=(uint64_t)heads*tokens*(padded/128)*144u+80u*144u;
    if(input>UINT64_C(2147483648) || output>UINT64_C(2147483648) ||
       packed>UINT64_C(2147483648) || blocks>INT_MAX || blocks*34u>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Flash per-head matrix exceeds bounded indexing");
    lie_glm53_mmq_heads_plan p={0};p.type=type;p.columns=k;p.rows=m;p.heads=heads;
    p.tokens=tokens;p.tile_columns=tile?tile:tokens<=16?16:tokens<=32?32:tokens<=64?64:80;
    p.padded_columns=padded;p.input_token_floats=heads*k;p.input_head_floats=k;
    p.weight_row_blocks=k/32;p.weight_head_blocks=m*(k/32);
    p.packed_head_words=tokens*(padded/128)*36u;
    p.output_token_floats=heads*m;p.output_head_floats=m;
    p.input_bytes=(size_t)input;p.output_bytes=(size_t)output;p.weight_bytes=(size_t)(blocks*34u);
    p.packed_bytes=(size_t)packed;p.scratch_bytes=aligned(p.packed_bytes);
    if(p.scratch_bytes>UINT64_C(2147483648))
        return fail(e,LIE_RESOURCE_LIMIT,"Flash per-head scratch exceeds buffer limit");
    *out=p;return LIE_OK;
}
