/* SPDX-License-Identifier: MIT */
/* Adapt Antirez's explicit per-head PLE table indexing to an active LIE state. */
#include "lie/cuda_qwen4exp_ple_rows.h"
#include <stdint.h>
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status status,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}
static int span(const void *pointer,size_t bytes,size_t alignment) {
    uintptr_t at=(uintptr_t)pointer;
    return at&&!(at%alignment)&&bytes<=UINTPTR_MAX-at;
}
static int overlap(const void *a,size_t an,const void *b,size_t bn) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return an&&bn&&(x<y?y-x<an:x-y<bn);
}
static int mul_size(size_t a,size_t b,size_t *out) {
    if(a&&b>SIZE_MAX/a)return 0;
    *out=a*b;return 1;
}

lie_status lie_cuda_qwen4exp_ple_rows_plan(const lie_qwen4exp_gguf *model,
    lie_cuda_qwen_state *state,lie_cuda_qwen_state_ticket ticket,
    uint32_t *row_ids,size_t capacity,uint32_t *row_count,lie_error *e) {
    if(!model||!state||!row_ids||!row_count||ticket.owner!=state||!ticket.generation)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp active PLE row plan request");
    lie_cuda_qwen_state_status status;
    lie_status s=lie_cuda_qwen_state_snapshot(state,&status,e);if(s!=LIE_OK)return s;
    if(status.phase!=LIE_QWEN_STATE_ACTIVE||status.generation!=ticket.generation||
       !status.rows)
        return fail(e,LIE_INVALID,"Qwen4Exp PLE rows require the active state ticket");
    lie_cuda_qwen_state_view view;
    s=lie_cuda_qwen_state_borrow(state,&view,e);if(s!=LIE_OK)return s;
    lie_qwen_ngram_options options;
    s=lie_qwen4exp_ngram_options(model,&options,e);if(s!=LIE_OK)return s;
    if(options.order<2u||options.order>LIE_QWEN4EXP_NGRAM_ORDER)
        return fail(e,LIE_INVALID,"Qwen4Exp PLE hash order exceeds the State adapter");
    const size_t history_count=(size_t)options.order-1u;
    const size_t heads=(size_t)(options.order-1u)*options.heads_per_order;
    if(view.rows!=status.rows||view.history_tokens!=history_count||
       !view.history||!view.tokens||!heads)
        return fail(e,LIE_INVALID,"Qwen4Exp state view differs from its PLE hash profile");
    size_t count=0,id_bytes=0,token_bytes=0;
    if(!mul_size((size_t)status.rows,heads,&count)||count>UINT32_MAX||
       !mul_size(count,sizeof(*row_ids),&id_bytes)||
       !mul_size((size_t)status.rows,sizeof(*view.tokens),&token_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE row extents overflow host size");
    if(capacity<count)
        return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp PLE row ID output is too small");
    const size_t history_bytes=history_count*sizeof(*view.history);
    if(!span(row_ids,id_bytes,_Alignof(uint32_t))||
       !span(view.history,history_bytes,_Alignof(int32_t))||
       !span(view.tokens,token_bytes,_Alignof(int32_t))||
       !span(row_count,sizeof(*row_count),_Alignof(uint32_t))||
       overlap(row_ids,id_bytes,view.history,history_bytes)||
       overlap(row_ids,id_bytes,view.tokens,token_bytes)||
       overlap(row_ids,id_bytes,row_count,sizeof(*row_count))||
       overlap(row_count,sizeof(*row_count),view.history,history_bytes)||
       overlap(row_count,sizeof(*row_count),view.tokens,token_bytes))
        return fail(e,LIE_INVALID,"Invalid or aliased Qwen4Exp PLE row spans");
    /* The hash planner consumes newest-first lags from chronological State. */
    int32_t lags[LIE_QWEN4EXP_NGRAM_ORDER-1u],tail[LIE_QWEN4EXP_NGRAM_ORDER-1u];
    for(size_t j=0;j<history_count;++j)
        lags[j]=view.history[history_count-1u-j];
    if(!lie_qwen_ngram_plan(&options,lags,history_count,view.tokens,
        status.rows,row_ids,capacity,tail,history_count))
        return fail(e,LIE_INVALID,"Qwen4Exp model metadata or active tokens cannot plan PLE rows");
    *row_count=(uint32_t)count;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_ple_rows_forecast(const lie_qwen4exp_gguf *model,
    lie_cuda_qwen_state *state,lie_cuda_qwen_state_ticket ticket,
    const int32_t *next,uint32_t next_rows,uint32_t *row_ids,size_t capacity,
    uint32_t *row_count,lie_error *e) {
    if(!model||!state||!next||!next_rows||!row_ids||!row_count||
       ticket.owner!=state||!ticket.generation)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp PLE forecast request");
    lie_cuda_qwen_state_status status;
    lie_status s=lie_cuda_qwen_state_snapshot(state,&status,e);if(s!=LIE_OK)return s;
    if(status.phase!=LIE_QWEN_STATE_ACTIVE||status.generation!=ticket.generation||!status.rows)
        return fail(e,LIE_INVALID,"Qwen4Exp PLE forecast requires the active ticket");
    lie_cuda_qwen_state_view view;
    s=lie_cuda_qwen_state_borrow(state,&view,e);if(s!=LIE_OK)return s;
    lie_qwen_ngram_options options;
    s=lie_qwen4exp_ngram_options(model,&options,e);if(s!=LIE_OK)return s;
    const lie_qwen4exp_config *c=lie_qwen4exp_gguf_config(model);
    const size_t history_count=(size_t)options.order-1u;
    const size_t heads=history_count*options.heads_per_order;
    if(!c||!c->vocabulary||options.order<2u||options.order>LIE_QWEN4EXP_NGRAM_ORDER||
       view.rows!=status.rows||view.history_tokens!=history_count||!heads)
        return fail(e,LIE_INVALID,"Qwen4Exp PLE forecast profile differs from state");
    size_t count=0,id_bytes=0,token_bytes=0,next_bytes=0;
    if(!mul_size(next_rows,heads,&count)||count>UINT32_MAX||
       !mul_size(count,sizeof(*row_ids),&id_bytes)||
       !mul_size(view.rows,sizeof(*view.tokens),&token_bytes)||
       !mul_size(next_rows,sizeof(*next),&next_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE forecast extents overflow");
    if(capacity<count)return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp PLE forecast output is too small");
    const size_t history_bytes=history_count*sizeof(*view.history);
    if(!span(row_ids,id_bytes,_Alignof(uint32_t))||
       !span(row_count,sizeof(*row_count),_Alignof(uint32_t))||
       !span(next,next_bytes,_Alignof(int32_t))||
       !span(view.tokens,token_bytes,_Alignof(int32_t))||
       !span(view.history,history_bytes,_Alignof(int32_t))||
       overlap(row_ids,id_bytes,row_count,sizeof(*row_count))||
       overlap(row_ids,id_bytes,next,next_bytes)||
       overlap(row_ids,id_bytes,view.tokens,token_bytes)||
       overlap(row_ids,id_bytes,view.history,history_bytes)||
       overlap(row_count,sizeof(*row_count),next,next_bytes)||
       overlap(row_count,sizeof(*row_count),view.tokens,token_bytes)||
       overlap(row_count,sizeof(*row_count),view.history,history_bytes))
        return fail(e,LIE_INVALID,"Invalid or aliased Qwen4Exp PLE forecast spans");
    for(uint32_t i=0;i<next_rows;++i)
        if(next[i]<0||(uint32_t)next[i]>=c->vocabulary)
            return fail(e,LIE_INVALID,"Qwen4Exp PLE forecast token is outside vocabulary");
    int32_t raw_tail[LIE_QWEN4EXP_NGRAM_ORDER-1u],tail[LIE_QWEN4EXP_NGRAM_ORDER-1u];
    for(size_t j=0;j<history_count;++j)
        raw_tail[j]=j<view.rows?view.tokens[view.rows-1u-j]:
            view.history[history_count-1u-(j-view.rows)];
    if(!lie_qwen_ngram_plan(&options,raw_tail,history_count,next,next_rows,
        row_ids,capacity,tail,history_count))
        return fail(e,LIE_INVALID,"Qwen4Exp PLE forecast cannot plan next chunk");
    *row_count=(uint32_t)count;return LIE_OK;
}
