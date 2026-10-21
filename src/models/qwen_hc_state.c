/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc_state.h"
lie_qwen_hc_next_norm_route lie_qwen_hc_next_norm_route_make(
        const float *next_norm,bool steering_ffn) {
    lie_qwen_hc_next_norm_route route={
        .combine_gamma=steering_ffn?NULL:next_norm,
        .invalidate_stages=steering_ffn,
        .normed=!steering_ffn&&next_norm!=NULL};
    return route;
}
bool lie_qwen_hc_norm_rows(uint32_t rows) {
    return rows==2048||rows==4096||rows==8192;
}
void lie_qwen_hc_norm_clear(lie_qwen_hc_norm_state *s) {
    s->residual=NULL;s->gamma=NULL;s->scales=NULL;s->rows=0;
}
bool lie_qwen_hc_norm_publish(lie_qwen_hc_norm_state *s,
        const float *residual,const float *gamma,float *scales,uint32_t rows) {
    lie_qwen_hc_norm_clear(s);
    if(!residual||!gamma||!scales||!lie_qwen_hc_norm_rows(rows))return false;
    s->residual=residual;s->gamma=gamma;s->scales=scales;s->rows=rows;
    return true;
}
bool lie_qwen_hc_norm_matches(const lie_qwen_hc_norm_state *s,
        const float *residual,const float *gamma,uint32_t rows) {
    return lie_qwen_hc_norm_rows(s->rows)&&s->scales&&
        s->residual==residual&&s->gamma==gamma&&s->rows==rows;
}
bool lie_qwen_hc_combine_begin(lie_qwen_hc_state *s,bool wide_mixer,
        bool matrix_rows,bool has_gamma,uint32_t rows,uint32_t max_batch,
        uint32_t hidden,uint32_t streams,size_t max_half_cols) {
    lie_qwen_hc_norm_clear(&s->deferred);
    s->xn_half=wide_mixer&&matrix_rows&&has_gamma;
    return !wide_mixer&&lie_qwen_hc_norm_rows(rows)&&rows<=max_batch&&
        has_gamma&&streams==4&&hidden==2560&&
        (uint64_t)hidden*streams<=max_half_cols;
}
bool lie_qwen_hc_take_f32(lie_qwen_hc_state *s) {
    bool pending=s->moe_f32_pending;
    if(pending)s->moe_f32_pending=false;
    return pending;
}
bool lie_qwen_hc_take_moe(lie_qwen_hc_state *s,bool *q2_half) {
    if(!s->moe_pending)return false;
    s->moe_pending=false;
    *q2_half=s->moe_q2_half_pending;
    s->moe_q2_half_pending=false;
    return true;
}
void lie_qwen_hc_publish_moe(lie_qwen_hc_state *s,bool is_block_output,bool compact_down) {
    s->moe_pending=is_block_output;
    s->moe_q2_half_pending=compact_down&&s->moe_pending;
}
bool lie_qwen_hc_take_shared_half(lie_qwen_hc_state *s) {
    bool ready=s->shared_half_ready;
    if(ready)s->shared_half_ready=false;
    return ready;
}

void lie_qwen_hc_inject_clear(lie_qwen_hc_inject_ticket *t) {
    if(t)*t=(lie_qwen_hc_inject_ticket){0};
}
bool lie_qwen_hc_inject_publish(lie_qwen_hc_inject_ticket *t,
        const float *residual,const float *gamma,const float *normalized,
        const float *weights,float *partials,uint32_t rows) {
    lie_qwen_hc_inject_clear(t);
    if(!t||!residual||!gamma||!normalized||!weights||!partials||rows!=2048)
        return false;
    *t=(lie_qwen_hc_inject_ticket){residual,gamma,normalized,weights,partials,rows};
    return true;
}
bool lie_qwen_hc_inject_take(lie_qwen_hc_inject_ticket *t,
        const float *residual,const float *gamma,const float *normalized,
        const float *weights,float *partials,uint32_t rows,bool eligible) {
    if(!t)return false;
    const bool matches=eligible&&rows==2048&&t->rows==rows&&
        t->residual==residual&&t->gamma==gamma&&t->normalized==normalized&&
        t->weights==weights&&t->partials==partials;
    lie_qwen_hc_inject_clear(t);
    return matches;
}

void lie_qwen_hc_deferred_inject_clear(lie_qwen_hc_deferred_inject_ticket *t) {
    if(t)*t=(lie_qwen_hc_deferred_inject_ticket){0};
}
bool lie_qwen_hc_deferred_inject_publish(lie_qwen_hc_deferred_inject_ticket *t,
        const lie_qwen_hc_norm_state *n,const float *weights,float *partials) {
    lie_qwen_hc_deferred_inject_clear(t);
    if(!t||!n||!n->residual||!n->gamma||!n->scales||n->rows!=2048||
       !weights||!partials)return false;
    *t=(lie_qwen_hc_deferred_inject_ticket){*n,weights,partials};
    return true;
}
bool lie_qwen_hc_deferred_inject_take(lie_qwen_hc_deferred_inject_ticket *t,
        const lie_qwen_hc_norm_state *n,const float *weights,float *partials,
        bool eligible) {
    if(!t)return false;
    const bool matches=eligible&&n&&n->rows==2048&&n->scales&&
        lie_qwen_hc_norm_matches(&t->norm,n->residual,n->gamma,n->rows)&&
        t->norm.scales==n->scales&&t->weights==weights&&weights&&
        t->partials==partials&&partials;
    lie_qwen_hc_deferred_inject_clear(t);
    return matches;
}
