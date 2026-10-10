/* SPDX-License-Identifier: MIT */
/* Independently translated from frozen TensorFold prompt_plan.pass_limit and
 * qwen4_exp.cuda.multi priority/piece/timing methods (pin17c73e18, upstream MIT).
 * Original source/notices remain in third_party; no numerical CPU forward. */
#include "lie/prompt_policy.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static int timing_valid(const lie_prompt_policy_timing *t) {
    return t && t->has_round<=1 && t->has_row<=1 && isfinite(t->round_seconds) &&
        isfinite(t->row_seconds) && t->round_seconds>=0 && t->row_seconds>=0;
}
lie_status lie_prompt_policy_limit(const lie_prompt_policy_options *o,const lie_prompt_policy_timing *t,uint32_t live,uint32_t *out,lie_error *e) {
    if(!o || !out || !timing_valid(t) || live>1 || !o->rows || !o->live_rows || !o->ends || !o->guard || !isfinite(o->share))
        return fail(e,"Invalid prompt policy dimensions or timing");
    uint32_t limit=live && o->live_rows<o->rows?o->live_rows:o->rows;
    if(!live || o->share<=0 || !t->has_round || !t->has_row || !t->round_seconds || !t->row_seconds) {*out=limit;return LIE_OK;}
    double denominator=o->share*t->row_seconds;
    if(!isfinite(denominator) || denominator<=0)return fail(e,"Prompt share timing is outside the finite range");
    double ratio=t->round_seconds/denominator;
    if(!isfinite(ratio))return fail(e,"Prompt share row estimate is outside the finite range");
    /* Python first applies int(ratio), then integer // 64. Dividing the
     * floating ratio by 64 first can round up across an exact 64-row edge. */
    if(ratio>=(double)UINT64_MAX) {*out=limit;return LIE_OK;}
    uint64_t chosen=((uint64_t)ratio/64u)*64u;
    if(chosen<o->minimum)chosen=o->minimum;
    *out=chosen>=limit?limit:(uint32_t)chosen;return LIE_OK;
}
static int before(const lie_prompt_policy_request *a,const lie_prompt_policy_request *b,uint32_t guard) {
    uint32_t ad=a->passed>=guard,bd=b->passed>=guard;
    if(ad!=bd)return ad>bd;
    if(ad && a->passed!=b->passed)return a->passed>b->passed;
    if(a->background!=b->background)return a->background<b->background;
    uint32_t ar=a->length-a->start,br=b->length-b->start;
    if(ar!=br)return ar<br;
    return a->arrival<b->arrival;
}
lie_status lie_prompt_policy_select(const lie_prompt_policy_options *o,const lie_prompt_policy_timing *t,uint32_t live,const lie_prompt_policy_request *requests,uint32_t n,lie_prompt_policy_piece *out,uint32_t capacity,uint32_t *count,lie_error *e) {
    if(!count || n>LIE_PROMPT_POLICY_MAX || (n && !requests) || (capacity && !out))return fail(e,"Invalid prompt selection destinations");
    uint32_t room;lie_status status=lie_prompt_policy_limit(o,t,live,&room,e);if(status!=LIE_OK)return status;
    uint32_t order[LIE_PROMPT_POLICY_MAX];lie_prompt_policy_piece pieces[LIE_PROMPT_POLICY_MAX];
    for(uint32_t i=0;i<n;++i) {
        const lie_prompt_policy_request *r=requests+i;
        if(r->start>r->length || r->background>1 || (r->next_stop && (r->next_stop<=r->start || r->next_stop>r->length)))
            return fail(e,"Invalid prompt position or next stop");
        for(uint32_t j=0;j<i;++j)if(requests[j].slot==r->slot || requests[j].arrival==r->arrival)return fail(e,"Duplicate prompt slot or arrival");
        uint32_t at=i;while(at && before(r,requests+order[at-1],o->guard)) {order[at]=order[at-1];--at;}order[at]=i;
    }
    uint32_t selected=0,ends=0;
    for(uint32_t i=0;i<n;++i) {
        const lie_prompt_policy_request *r=requests+order[i];uint32_t stop=r->next_stop?r->next_stop:r->length;
        uint32_t rows=stop-r->start;if(rows>room)rows=room;
        uint32_t ending=r->start+rows==r->length;
        if(!rows || (ending && ends==o->ends))break;
        if(selected==capacity)return fail(e,"Prompt piece destination is too small");
        pieces[selected++]=(lie_prompt_policy_piece){r->slot,r->start,rows,ending};room-=rows;ends+=ending;
    }
    if(selected)memmove(out,pieces,(size_t)selected*sizeof(*out));
    *count=selected;return LIE_OK;
}
lie_status lie_prompt_policy_forecast(uint32_t rows,const lie_prompt_policy_request *requests,uint32_t n,const lie_prompt_policy_piece *selected,uint32_t k,lie_prompt_policy_piece *out,uint32_t capacity,uint32_t *count,lie_error *e) {
    if(!rows || !count || n>LIE_PROMPT_POLICY_MAX || k>LIE_PROMPT_POLICY_MAX || (n && !requests) || (k && !selected) || (capacity && !out))return fail(e,"Invalid prompt forecast dimensions");
    for(uint32_t i=0;i<n;++i) {
        if(requests[i].start>requests[i].length)return fail(e,"Invalid prompt forecast position");
        for(uint32_t j=0;j<i;++j)if(requests[j].slot==requests[i].slot)return fail(e,"Duplicate prompt forecast slot");
    }
    lie_prompt_policy_piece future[LIE_PROMPT_POLICY_MAX];uint32_t made=0;
    for(uint32_t i=0;i<k;++i) {
        const lie_prompt_policy_piece *s=selected+i;const lie_prompt_policy_request *r=NULL;
        for(uint32_t j=0;j<i;++j)if(selected[j].slot==s->slot)return fail(e,"Duplicate selected forecast slot");
        for(uint32_t j=0;j<n;++j)if(requests[j].slot==s->slot)r=requests+j;
        if(!r || s->start!=r->start || !s->rows || s->rows>r->length-r->start || s->logits!=(s->rows==r->length-r->start))return fail(e,"Selected forecast piece does not match its prompt");
        uint32_t start=s->start+s->rows,left=r->length-start;if(!left)continue;
        if(made==capacity)return fail(e,"Prompt forecast destination is too small");
        uint32_t take=left<rows?left:rows;future[made++]=(lie_prompt_policy_piece){s->slot,start,take,take==left};
    }
    if(made)memmove(out,future,(size_t)made*sizeof(*out));
    *count=made;return LIE_OK;
}
lie_status lie_prompt_policy_timed(lie_prompt_policy_timing *t,double seconds,uint32_t rows,lie_error *e) {
    if(!timing_valid(t) || !isfinite(seconds) || seconds<0)return fail(e,"Invalid prompt round duration");
    lie_prompt_policy_timing next=*t;
    if(rows) {
        double extra=fmax(0,seconds-(t->has_round?t->round_seconds:0))/rows;
        next.row_seconds=t->has_row?0.7*t->row_seconds+0.3*extra:extra;next.has_row=1;
    } else {next.round_seconds=t->has_round?0.7*t->round_seconds+0.3*seconds:seconds;next.has_round=1;}
    *t=next;return LIE_OK;
}
lie_status lie_prompt_policy_after_grammar(uint32_t selected_live,uint32_t ready_live,
    uint32_t *return_round,lie_error *e) {
    if(!return_round || selected_live>LIE_PROMPT_POLICY_MAX || ready_live>selected_live)
        return fail(e,"Invalid post-grammar live stream counts");
    *return_round=selected_live && !ready_live;
    return LIE_OK;
}
lie_status lie_prompt_policy_fill_continue(uint32_t live_before,uint32_t selected_pieces,
    uint32_t live_after,uint32_t waiting_foreground,uint32_t held_foreground,
    uint32_t *continue_round,lie_error *e) {
    if(!continue_round || live_before>1 || live_after>1 || held_foreground>1 ||
       held_foreground>waiting_foreground)
        return fail(e,"Invalid original prompt-fill continuation state");
    /* Selected converged C1 enters _fill only without a live decoder. _fill
     * stops after a pass when a stream joined or Scheduler.arrived()
     * sees a queued foreground request. Scheduler.held is outside that queue.
     * A newly joined stream then decodes in this same MultiDecoder.round. */
    *continue_round=!live_before && selected_pieces &&
        (live_after || waiting_foreground==held_foreground);
    return LIE_OK;
}
