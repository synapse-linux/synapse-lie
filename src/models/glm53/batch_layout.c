/* SPDX-License-Identifier: MIT */
#include "batch_internal.h"
#include "index_plan.h"
#include "qwen_routed_internal.h"
#include "qwen_dense_internal.h"
#include "mha_internal.h"
#include "latent_prefill_internal.h"
#include <stdio.h>
#include <string.h>
#ifndef LIE_GLM53_INDEX_SCORE_TILE512
#define LIE_GLM53_INDEX_SCORE_TILE512 0
#endif
#ifndef LIE_GLM53_DSA_VERIFY_SPLIT
#define LIE_GLM53_DSA_VERIFY_SPLIT 0
#endif
lie_status lie_glm53_batch_plan_make(uint32_t context,uint32_t tokens,
    lie_glm53_batch_plan *out,lie_error *e) {
    if(!out || !context || context>1048576 || !tokens || tokens>LIE_GLM53_MAX_BATCH_TOKENS || tokens>context) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid Flash prefill workspace geometry");
        return LIE_INVALID;
    }
    lie_glm53_batch_plan p;memset(&p,0,sizeof(p));p.tokens=tokens;p.context=context;
    const uint32_t width[GB_BUFFERS]={
        [GB_HC0]=16384,[GB_HC1]=16384,[GB_HC2]=16384,[GB_FLAT]=16384,
        [GB_MIX]=24,[GB_SPLIT]=24,[GB_COLLAPSED]=4096,[GB_NORM]=4096,
        [GB_ATTN]=4096,[GB_FFN]=4096,[GB_Q]=8192,[GB_K]=8192,[GB_V]=8192,
        [GB_GATE]=8192,[GB_BETA]=64,[GB_OUT_GATE]=8192,[GB_KDA_OUT]=8192,
        [GB_LOWRANK]=128,[GB_Q_RANK]=1536,[GB_Q_NORM]=1536,[GB_DSA_Q]=16384,
        [GB_KV]=512,[GB_KV_NORM]=512,[GB_Q_LOW]=32768,[GB_ATTENDED]=32768,
        [GB_HEADS]=16384,[GB_INDEX_RAW]=128,[GB_INDEX_GATE]=128,[GB_INDEX_Q]=4096,
        [GB_INDEX_WEIGHTS]=32,[GB_SELECTED]=2051,[GB_FF_GATE]=16384,
        [GB_FF_UP]=16384,[GB_FF_MID]=16384,[GB_SHARED]=4096,[GB_EXPERT]=32768,
        [GB_ROUTE_LOGITS]=288,[GB_ROUTE_IDS]=8,[GB_ROUTE_WEIGHTS]=8,[GB_TOKENS]=1};
    for(unsigned i=0;i<GB_BUFFERS;++i)p.bytes[i]=(size_t)tokens*width[i]*4;
#if LIE_GLM53_DSA_VERIFY_SPLIT
    /* Multi-query MTP DSA partials: per token/head/split (m,l,512-D acc). */
    {
        const size_t verify=(size_t)3*64*LIE_GLM53_DSA_VERIFY_SPLITS*(512+2)*sizeof(float);
        if(verify>p.bytes[GB_EXPERT])p.bytes[GB_EXPERT]=verify;
    }
#endif
    uint32_t score_tokens=tokens;
#if LIE_GLM53_INDEX_SCORE_TILE512
    if(context>=LIE_GLM53_INDEX_SCORE_TILE512_MIN_CONTEXT && score_tokens>512) {
        uint32_t tile_rows=LIE_GLM53_INDEX_SCORE_TILE_ROWS(context);
        score_tokens=score_tokens<tile_rows?score_tokens:tile_rows;
    }
#endif
    p.bytes[GB_SCORES]=(size_t)score_tokens*(context/4?context/4:1)*4;
    p.bytes[GB_FAULT]=4;
#if LIE_GLM53_HC_FUSED_PREFILL
    /* Kyojin two-pass fused mHC partials. Keep the host layout calculation in
     * lockstep with the launcher: 64-thread chunks, vector4 columns, and the
     * same occupancy target based on token rows. */
    uint32_t hc_target_chunks=512u/tokens;
    if(!hc_target_chunks)hc_target_chunks=1;
    if(hc_target_chunks>128)hc_target_chunks=128;
    uint32_t hc_target_cols=(16384u+hc_target_chunks-1u)/hc_target_chunks;
    uint32_t hc_chunk_cols=((hc_target_cols+255u)/256u)*256u;
    uint32_t hc_chunks=(16384u+hc_chunk_cols-1u)/hc_chunk_cols;
    size_t hc_partials=hc_chunks>1?(size_t)tokens*hc_chunks*25u*4u:0;
    if(hc_partials>p.bytes[GB_SCRATCH])p.bytes[GB_SCRATCH]=hc_partials;
#endif
    const uint32_t dense_geometry[][2]={{16384,4096},{2560,2048}};
    for(unsigned i=0;i<2;++i) {
        lie_glm53_dense_plan d;
        lie_status status=lie_glm53_dense_plan_make(dense_geometry[i][0],
            dense_geometry[i][1],tokens,&d,e);
        if(status!=LIE_OK)return status;
        if(d.scratch_bytes>p.bytes[GB_SCRATCH])p.bytes[GB_SCRATCH]=d.scratch_bytes;
    }
    /* Highest dense input width, each actual routed input and their per-format
     * layouts. A single owned region is reused in FIFO order, never cached by
     * input pointer. The role geometry is verified again by matrix dispatch. */
    const uint32_t geometry[][6]={
        {8,16384,4096,1,1,0},{12,4096,8192,1,1,0},
        {16,4096,2048,288,8,0},{10,2048,4096,288,8,1}};
    for(unsigned i=0;i<sizeof(geometry)/sizeof(geometry[0]);++i) {
        lie_glm53_mmq_plan m;
        lie_status s=lie_glm53_mmq_plan_make(geometry[i][0],geometry[i][1],
            geometry[i][2],tokens,geometry[i][3],geometry[i][4],geometry[i][5],0,&m,e);
        if(s!=LIE_OK)return s;
        size_t packed=(m.packed_bytes+255u)&~(size_t)255u;
        if(packed>p.bytes[GB_SCRATCH])p.bytes[GB_SCRATCH]=packed;
    }
    /* Original DSA Q8 projections use64 independent head channels. Quantizer
     * channel spacing pads K256 to512; include that geometry explicitly even
     * though the actual maximum remains the routed gate/up packed extent. */
    const uint32_t heads_geometry[][2]={{256,512},{512,256}};
    for(unsigned i=0;i<2;++i) {
        lie_glm53_mmq_heads_plan h;
        lie_status status=lie_glm53_mmq_heads_make(8,heads_geometry[i][0],
            heads_geometry[i][1],64,tokens,0,&h,e);
        if(status!=LIE_OK)return status;
        if(h.scratch_bytes>p.bytes[GB_SCRATCH])p.bytes[GB_SCRATCH]=h.scratch_bytes;
    }
    lie_glm53_mmq_routes routes;
    lie_status status=lie_glm53_mmq_routes_make(tokens,288,8,&routes,e);
    if(status!=LIE_OK)return status;
    p.bytes[GB_MAPS]=routes.bytes;
    /* The paired route no longer materializes UP. Reuse that allocation for
     * half input, scaled middle and compact maps. At a one-token capacity
     * only, map padding may exceed the old UP extent; account for it here. */
    lie_glm53_routed_plan compact;
    status=lie_glm53_routed_plan_make(tokens,4096,2048,288,8,&compact,e);
    if(status!=LIE_OK)return status;
    if(compact.scratch_bytes>p.bytes[GB_FF_UP])p.bytes[GB_FF_UP]=compact.scratch_bytes;
    /* The dense attention window may include a saved prefix larger than the
     * current chunk. Reuse retired low/attended/expert storage, but size it
     * for the whole bounded prefix; token count alone is insufficient. */
    if(tokens>16 && tokens<=2048) {
        uint32_t prefix=context<2048?context:2048;
        lie_glm53_mha_plan mha;
        status=lie_glm53_mha_plan_make(prefix-tokens,tokens,&mha,e);
        if(status!=LIE_OK)return status;
        if(mha.cache_bytes>p.bytes[GB_Q_LOW])p.bytes[GB_Q_LOW]=mha.cache_bytes;
        if(mha.cache_bytes>p.bytes[GB_ATTENDED])p.bytes[GB_ATTENDED]=mha.cache_bytes;
        if(mha.workspace_bytes>p.bytes[GB_EXPERT])p.bytes[GB_EXPERT]=mha.workspace_bytes;
        if(context>2048) {
            lie_glm53_latent_prefill_plan sparse;
            status=lie_glm53_latent_prefill_plan_make(context-tokens,tokens,context,&sparse,e);
            if(status!=LIE_OK)return status;
            if(sparse.workspace_bytes>p.bytes[GB_EXPERT])p.bytes[GB_EXPERT]=sparse.workspace_bytes;
        }
    }
#if LIE_GLM53_BATCH_STAGE_REUSE
    const unsigned retired[]={GB_Q_LOW,GB_ATTENDED,GB_DSA_Q};
    for(unsigned i=0;i<sizeof(retired)/sizeof(retired[0]);++i) {
        const unsigned backing=(unsigned)lie_glm53_batch_stage_backing(retired[i],context);
        if(p.bytes[retired[i]]>p.bytes[backing])p.bytes[backing]=p.bytes[retired[i]];
    }
#endif
    for(unsigned i=0;i<GB_BUFFERS;++i) {
        if(!p.bytes[i] || p.bytes[i]>UINT64_C(2147483648) ||
           p.total_bytes>SIZE_MAX-p.bytes[i])return LIE_RESOURCE_LIMIT;
#if LIE_GLM53_BATCH_FLAT_HC2_ALIAS
        /* GB_FLAT is a short-lived prefill temporary; GB_HC2 is dead until
         * the later attention/FFN residual expansion overwrites it. */
        if(i==GB_FLAT)continue;
#endif
        if(lie_glm53_batch_stage_backing(i,context)!=(int)i)continue;
        p.total_bytes+=p.bytes[i];
    }
    *out=p;return LIE_OK;
}
lie_status lie_glm53_batch_plan_make_for_prefill(uint32_t context,
    uint32_t prefill_chunk,lie_glm53_batch_plan *out,lie_error *e) {
    if(!prefill_chunk) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid GLM prefill chunk capacity");
        return LIE_INVALID;
    }
    const uint32_t tokens=context<prefill_chunk?context:prefill_chunk;
    return lie_glm53_batch_plan_make(context,tokens,out,e);
}
