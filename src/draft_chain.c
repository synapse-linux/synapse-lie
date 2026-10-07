/* SPDX-License-Identifier: MIT */
/* Metadata policy translated from TensorFold17c73e18 qwen4_exp/cuda/multi.py
 * _draft_all; TensorFold contributors' MIT notice: third_party/TensorFold-LICENSE. */
#include "lie/draft.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_draft_chain {
    lie_draft_chain_options options;
    lie_draft_chain_phase phase;
    size_t storage_bytes;
    double confidence;
    uint32_t count,next_count,pick_count,generation,initial;
    uint32_t by_slot[LIE_DRAFT_MAX_SLOTS],room[LIE_DRAFT_MAX_SLOTS],copies[LIE_DRAFT_MAX_SLOTS],capacity[LIE_DRAFT_MAX_SLOTS];
    uint64_t positions[LIE_DRAFT_MAX_SLOTS];
    lie_draft_chain_result results[LIE_DRAFT_MAX_SLOTS];
    lie_draft_chain_window next[LIE_DRAFT_MAX_SLOTS];
    lie_draft_chain_pick_row picks[LIE_DRAFT_MAX_SLOTS];
    int32_t *keep,*tokens;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s;}
static int overlap(const void *a,size_t n,const void *b,size_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;}
static int input(lie_draft_chain *c,const void *p,size_t n,size_t align) {uintptr_t x=(uintptr_t)p;return x && !(x%align) && n<=UINTPTR_MAX-x && !overlap(c,c->storage_bytes,p,n);}
lie_status lie_draft_chain_plan(const lie_draft_chain_options *o,size_t *out,lie_error *e) {
    if(!o || !out || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || !o->slots || o->slots>LIE_DRAFT_MAX_SLOTS || o->depth>=65535 || !o->vocabulary || o->vocabulary>INT32_MAX)
        return fail(e,LIE_INVALID,"Invalid original draft chain geometry");
    uint64_t n=sizeof(lie_draft_chain)+(uint64_t)o->slots*(2*(uint64_t)o->depth+1)*sizeof(int32_t);
    if(n>SIZE_MAX || n>o->metadata_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Draft chain metadata exceeds budget");
    *out=(size_t)n;return LIE_OK;
}
lie_status lie_draft_chain_create(const lie_draft_chain_options *o,lie_draft_chain **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid draft chain destination");
    size_t bytes;lie_status r=lie_draft_chain_plan(o,&bytes,e);if(r!=LIE_OK)return r;
    lie_draft_chain *c=calloc(1,bytes);if(!c)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate draft chain metadata");
    c->options=*o;c->storage_bytes=bytes;c->keep=(int32_t*)(c+1);c->tokens=c->keep+(size_t)o->slots*(o->depth+1);*out=c;return LIE_OK;
}
lie_status lie_draft_chain_begin(lie_draft_chain *c,const lie_draft_chain_stream *streams,uint32_t n,double confidence,lie_error *e) {
    if(!c || (c->phase!=LIE_DRAFT_IDLE && c->phase!=LIE_DRAFT_DONE) || !n || n>c->options.slots || !isfinite(confidence) || confidence<0 || confidence>1 ||
       !input(c,streams,(size_t)n*sizeof(*streams),_Alignof(lie_draft_chain_stream)))return fail(e,LIE_INVALID,"Invalid draft chain admission");
    uint32_t used=0;
    for(uint32_t i=0;i<n;++i) {const lie_draft_chain_stream *s=streams+i;
        if(s->slot>=c->options.slots || (used&(1u<<s->slot)) || !s->keep_rows || s->keep_rows>c->options.depth+1 || s->remaining_outputs<s->keep_rows ||
           s->mtp_drafted>s->mtp_len || s->mtp_len>s->capacity || s->position>s->capacity || s->source_row>UINT32_MAX-s->keep_rows ||
           !input(c,s->keep_tokens,(size_t)s->keep_rows*4,_Alignof(int32_t)) ||
           (s->copy_count && (!input(c,s->copy_tokens,(size_t)s->copy_count*4,_Alignof(int32_t)))))return fail(e,LIE_INVALID,"Invalid original drafting stream");
        uint32_t room=s->remaining_outputs-s->keep_rows;if(room>c->options.depth)room=c->options.depth;
        if(room && s->keep_rows>s->capacity-(s->mtp_len-s->mtp_drafted))return fail(e,LIE_RESOURCE_LIMIT,"Draft absorption exceeds independent cache capacity");
        for(uint32_t j=0;j<s->keep_rows;++j)if(s->keep_tokens[j]<0 || (uint32_t)s->keep_tokens[j]>=c->options.vocabulary)return fail(e,LIE_INVALID,"Draft keep token outside vocabulary");
        for(uint32_t j=0;j<s->copy_count;++j)if(s->copy_tokens[j]<0 || (uint32_t)s->copy_tokens[j]>=c->options.vocabulary)return fail(e,LIE_INVALID,"Draft copy token outside vocabulary");
        used|=1u<<s->slot;
    }
    c->count=n;c->next_count=c->pick_count=c->generation=0;c->initial=1;c->confidence=confidence;
    for(uint32_t i=0;i<c->options.slots;++i)c->by_slot[i]=UINT32_MAX;
    for(uint32_t i=0;i<n;++i) {const lie_draft_chain_stream *s=streams+i;uint32_t slot=s->slot,room=s->remaining_outputs-s->keep_rows;
        if(room>c->options.depth)room=c->options.depth;
        c->by_slot[slot]=i;c->room[slot]=room;c->copies[slot]=s->copy_count<room?s->copy_count:room;c->capacity[slot]=s->capacity;c->positions[slot]=s->position;
        int32_t *tokens=c->tokens+(size_t)slot*c->options.depth,*keep=c->keep+(size_t)slot*(c->options.depth+1);
        c->results[i]=(lie_draft_chain_result){slot,s->mtp_len,s->mtp_drafted,0,tokens};
        if(room) {
            c->results[i].mtp_len-=s->mtp_drafted;c->results[i].mtp_drafted=0;
            memcpy(keep,s->keep_tokens,(size_t)s->keep_rows*4);
            if(c->copies[slot])memcpy(tokens,s->copy_tokens,(size_t)c->copies[slot]*4);
            c->next[c->next_count++]=(lie_draft_chain_window){slot,s->keep_rows,s->source_row,LIE_DRAFT_MAIN_STREAMS,keep};
        }
    }
    c->phase=c->next_count?LIE_DRAFT_NEXT:LIE_DRAFT_DONE;return LIE_OK;
}
lie_status lie_draft_chain_next(lie_draft_chain *c,const lie_draft_chain_window **out,uint32_t *n,lie_error *e) {
    if(!c || c->phase!=LIE_DRAFT_NEXT || !out || !n)return fail(e,LIE_INVALID,"Draft numerical windows are not ready");
    *out=c->next;*n=c->next_count;return LIE_OK;
}
lie_status lie_draft_chain_computed_begin(lie_draft_chain *c,lie_error *e) {
    if(!c || c->phase!=LIE_DRAFT_NEXT)return fail(e,LIE_INVALID,"No submitted draft computation");
    for(uint32_t i=0;i<c->next_count;++i) {lie_draft_chain_window w=c->next[i];lie_draft_chain_result *r=c->results+c->by_slot[w.slot];
        if(w.rows>c->capacity[w.slot]-r->mtp_len)return fail(e,LIE_RESOURCE_LIMIT,"Draft head context exceeds cache capacity");
    }
    for(uint32_t i=0;i<c->next_count;++i) {lie_draft_chain_window w=c->next[i];lie_draft_chain_result *r=c->results+c->by_slot[w.slot];
        r->mtp_len+=w.rows;if(!c->initial)++r->mtp_drafted;
    }
    c->phase=LIE_DRAFT_ABSORBED;return LIE_OK;
}
lie_status lie_draft_chain_copies(lie_draft_chain *c,uint32_t slot,const int32_t *tokens,uint32_t n,lie_error *e) {
    if(!c || c->phase!=LIE_DRAFT_ABSORBED || !c->initial || slot>=c->options.slots || c->by_slot[slot]==UINT32_MAX ||
       !c->room[slot] || n>c->room[slot] || (n && !input(c,tokens,(size_t)n*4,_Alignof(int32_t))))
        return fail(e,LIE_INVALID,"Copy proposals require the first submitted MTP absorption");
    for(uint32_t i=0;i<n;++i)if(tokens[i]<0 || (uint32_t)tokens[i]>=c->options.vocabulary)return fail(e,LIE_INVALID,"Copy proposal is outside vocabulary");
    if(n)memcpy(c->tokens+(size_t)slot*c->options.depth,tokens,(size_t)n*4);
    c->copies[slot]=n;return LIE_OK;
}
lie_status lie_draft_chain_computed_finish(lie_draft_chain *c,lie_error *e) {
    if(!c || c->phase!=LIE_DRAFT_ABSORBED)return fail(e,LIE_INVALID,"No absorbed draft cohort awaits row selection");
    c->pick_count=0;uint32_t at=0;
    for(uint32_t i=0;i<c->next_count;++i) {lie_draft_chain_window w=c->next[i];lie_draft_chain_result *r=c->results+c->by_slot[w.slot];
        if(c->initial && c->copies[w.slot])r->count=c->copies[w.slot];
        else c->picks[c->pick_count++]=(lie_draft_chain_pick_row){w.slot,i,at+w.rows-1,c->positions[w.slot]+1+c->generation};
        at+=w.rows;
    }
    c->initial=0;c->phase=c->pick_count?LIE_DRAFT_PICKS:LIE_DRAFT_DONE;return LIE_OK;
}
lie_status lie_draft_chain_computed(lie_draft_chain *c,lie_error *e) {
    lie_status r=lie_draft_chain_computed_begin(c,e);return r==LIE_OK?lie_draft_chain_computed_finish(c,e):r;
}
lie_status lie_draft_chain_pick_rows(lie_draft_chain *c,const lie_draft_chain_pick_row **out,uint32_t *n,lie_error *e) {
    if(!c || c->phase!=LIE_DRAFT_PICKS || !out || !n)return fail(e,LIE_INVALID,"Draft candidate rows are not ready");
    *out=c->picks;*n=c->pick_count;return LIE_OK;
}
lie_status lie_draft_chain_picked(lie_draft_chain *c,const lie_draft_pick *picks,uint32_t n,lie_error *e) {
    if(!c || c->phase!=LIE_DRAFT_PICKS || n!=c->pick_count || !input(c,picks,(size_t)n*sizeof(*picks),_Alignof(lie_draft_pick)))return fail(e,LIE_INVALID,"Invalid draft candidate cohort");
    for(uint32_t i=0;i<n;++i)if(picks[i].token<0 || (uint32_t)picks[i].token>=c->options.vocabulary || !isfinite(picks[i].probability) || picks[i].probability<0 || picks[i].probability>1)
        return fail(e,LIE_INVALID,"Invalid physical draft token or confidence");
    c->next_count=0;
    for(uint32_t i=0;i<n;++i) {lie_draft_chain_pick_row p=c->picks[i];lie_draft_chain_result *r=c->results+c->by_slot[p.slot];
        uint32_t low=c->confidence>0 && picks[i].probability<c->confidence;
        if(low && c->generation)continue;
        int32_t *tokens=c->tokens+(size_t)p.slot*c->options.depth;tokens[r->count++]=picks[i].token;
        if(!low && c->generation+1<c->room[p.slot])c->next[c->next_count++]=(lie_draft_chain_window){p.slot,1,p.residual_row,LIE_DRAFT_HEAD_STREAMS,tokens+r->count-1};
    }
    ++c->generation;c->phase=c->next_count?LIE_DRAFT_NEXT:LIE_DRAFT_DONE;return LIE_OK;
}
lie_status lie_draft_chain_results(lie_draft_chain *c,const lie_draft_chain_result **out,uint32_t *n,lie_error *e) {
    if(!c || !out || !n || c->phase==LIE_DRAFT_IDLE)return fail(e,LIE_INVALID,"Draft results are unavailable");
    *out=c->results;*n=c->count;return LIE_OK;
}
lie_draft_chain_phase lie_draft_chain_state(const lie_draft_chain *c) {return c?c->phase:LIE_DRAFT_IDLE;}
void lie_draft_chain_close(lie_draft_chain **c) {if(c) {free(*c);*c=NULL;}}
