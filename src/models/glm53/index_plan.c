/* SPDX-License-Identifier: MIT */
#include "index_plan.h"
#include <stdio.h>
lie_status lie_glm53_index_plan_make(uint32_t context,uint32_t position,
    uint32_t tokens,lie_glm53_index_plan *out,lie_error *e) {
    if(!out || !context || context>1048576 || !tokens || tokens>4096 ||
       position>=context || tokens>context-position) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid Flash causal selection geometry");
        return LIE_INVALID;
    }
    lie_glm53_index_plan p={0};
    p.context=context;p.position=position;p.tokens=tokens;
    p.score_stride=context/4?context/4:1;
    p.first_pools=(position+1)/4;p.last_pools=(position+tokens)/4;
    p.strategy=position+tokens<=2048?GLM_INDEX_DENSE:
        p.last_pools<=8192?GLM_INDEX_RADIX_8192:
        p.last_pools<=16384?GLM_INDEX_RADIX_16384:
        p.last_pools<=32768?GLM_INDEX_RADIX_32768:GLM_INDEX_RADIX_STREAM;
    p.threads=p.last_pools<=16384?256:512;
    p.score_bytes=(size_t)tokens*p.score_stride*4;
    p.selected_bytes=(size_t)tokens*2051*4;
    *out=p;return LIE_OK;
}
lie_status lie_glm53_index_selection_make(uint32_t context,uint32_t position,
    uint32_t tokens,bool reference,bool preview,int strategy_override,
    lie_glm53_index_selection *out,lie_error *e) {
    if(!out || strategy_override<-1 || strategy_override>GLM_INDEX_RADIX_STREAM ||
       (reference && (preview || strategy_override!=-1))) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid Flash selection request");
        return LIE_INVALID;
    }
    lie_glm53_index_plan geometry;
    lie_status status=lie_glm53_index_plan_make(context,position,tokens,&geometry,e);
    if(status!=LIE_OK)return status;
    const uint32_t selected=reference?GLM_INDEX_DENSE:
        strategy_override>=0?(uint32_t)strategy_override:geometry.strategy;
    const uint32_t capacity=selected==GLM_INDEX_RADIX_8192?8192:
        selected==GLM_INDEX_RADIX_16384?16384:
        selected==GLM_INDEX_RADIX_32768?32768:UINT32_MAX;
    if((preview && selected==GLM_INDEX_DENSE && position+tokens>2048) ||
       geometry.last_pools>capacity) {
        if(e)snprintf(e->message,sizeof(e->message),"Flash selection strategy cannot cover visible pools or preview");
        return LIE_INVALID;
    }
    lie_glm53_index_selection selection={0};
    selection.geometry=geometry;
    selection.score_type=GLM_INDEX_VALUE_F32;
    selection.output_type=GLM_INDEX_VALUE_I32;
    selection.selected_strategy=selected;
    selection.launch_threads=selected==GLM_INDEX_DENSE?1:
        selected<=GLM_INDEX_RADIX_16384?256:512;
    selection.reason=reference?GLM_INDEX_SELECTED_REFERENCE:
        strategy_override>=0?GLM_INDEX_SELECTED_OVERRIDE:GLM_INDEX_SELECTED_AUTO;
    selection.requested_strategy=strategy_override;
    selection.preview=preview;
    *out=selection;
    return LIE_OK;
}
lie_status lie_glm53_index_score_tile_make(uint32_t context,uint32_t position,
    uint32_t tokens,uint32_t offset,uint32_t tile_rows,
    lie_glm53_index_score_tile *out,lie_error *e) {
    if(!out || !tile_rows || tile_rows>2048 || (tile_rows%128) ||
       offset>=tokens || offset%tile_rows) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid Flash score tile offset");
        return LIE_INVALID;
    }
    lie_glm53_index_plan full;
    lie_status status=lie_glm53_index_plan_make(context,position,tokens,&full,e);
    if(status!=LIE_OK)return status;
    lie_glm53_index_score_tile tile={0};
    tile.offset=offset;tile.tokens=tokens-offset<tile_rows?tokens-offset:tile_rows;
    tile.position=position+offset;tile.score_stride=full.score_stride;
    tile.strategy=full.strategy;tile.full_key_rows=full.last_pools;
    tile.query_f32_offset=(size_t)offset*4096*4;
    tile.weights_f32_offset=(size_t)offset*32*4;
    tile.selected_offset=(size_t)offset*2051*4;
    tile.packed_query_bytes=(size_t)tile.tokens*4096*4;
    tile.score_bytes=(size_t)tile.tokens*tile.score_stride*4;
    tile.selected_bytes=(size_t)tile.tokens*2051*4;
    tile.maximum_offset=(size_t)tokens*4;
    *out=tile;return LIE_OK;
}
