/* SPDX-License-Identifier: MIT */
/* Original FlashNextEngine serial cache, bound to owned State/prefill APIs. */
#include "cuda_qwen_serial_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {if(!a || !b || !n || !m)return 0;uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;}
static lie_status checked(lie_cuda_qwen_serial_cache *c,uint32_t failed,lie_error *e) {
    if(!c || !c->owner)return fail(e,LIE_INVALID,"Missing original serial cache owner");
    lie_cuda_qwen_serial *p=c->owner;
    TRY(lie_qser_owner(p,1,e));
    if(p->cache!=c || p->cache_enter || p->prefill_enter)return fail(e,LIE_INVALID,"Original serial cache is detached or reentered");
    p->cache_enter=1;uint32_t own=c->prefill && p->prefill==c->prefill;if(own)p->prefill_enter=1;
    lie_status r=lie_qser_owner(p,failed,e);p->prefill_enter=0;p->cache_enter=0;if(r!=LIE_OK)return r;
    if(!failed && (c->phase==LIE_QSCACHE_FAILED || c->closing))return fail(e,LIE_BACKEND_FAILED,"Original serial cache is poisoned or closing");
    return LIE_OK;
}
static lie_status poison(lie_cuda_qwen_serial_cache *c,lie_status r) {c->phase=LIE_QSCACHE_FAILED;return lie_qser_poison(c->owner,r);}
static int order(const void *a,const void *b) {int32_t x=*(const int32_t *)a,y=*(const int32_t *)b;return x<y?-1:x>y;}
lie_status lie_cuda_qwen_serial_cache_create(lie_cuda_qwen_serial *p,const lie_cuda_qwen_serial_cache_markers *markers,
    lie_cuda_qwen_serial_cache **out,lie_error *e) {
    TRY(lie_qser_owner(p,0,e));
    if(p->parent || p->cache || p->prefill || p->kept_count || p->phase!=LIE_QSER_IDLE || p->warm_active || p->mtp_phase!=LIE_QSER_MTP_IDLE ||
       p->output_borrowed || p->finish_queued || !lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_cache *)) || *out)
        return fail(e,LIE_INVALID,"Original serial cache requires an idle primary and empty external destination");
    lie_cuda_qwen_serial_cache_markers empty={1,sizeof(empty),0,0,NULL,NULL};const lie_cuda_qwen_serial_cache_markers *m=markers?markers:&empty;
    if(!lie_qser_destination(p,m,sizeof(*m),_Alignof(lie_cuda_qwen_serial_cache_markers)) || overlap(m,sizeof(*m),out,sizeof(*out)) ||
       (m->opener_count && (!lie_qser_destination(p,m->openers,(size_t)m->opener_count*4,_Alignof(int32_t)) || overlap(m->openers,(uint64_t)m->opener_count*4,out,sizeof(*out)))) ||
       (m->assistant_count && (!lie_qser_destination(p,m->assistant,(size_t)m->assistant_count*4,_Alignof(int32_t)) || overlap(m->assistant,(uint64_t)m->assistant_count*4,out,sizeof(*out)))))
        return fail(e,LIE_INVALID,"Original serial cache marker input aliases retained storage");
    lie_cuda_qwen_serial_cache_sizes sizes;TRY(lie_cuda_qwen_serial_cache_plan(p->compute.host,&p->options,m,&sizes,e));
    lie_cuda_qwen_serial_resources *base=p->resources;
    if(sizes.kept_peak_device_bytes>base->layout.options.device_budget_bytes-base->reserved_device ||
       sizes.metadata_bytes>base->layout.options.metadata_budget_bytes-base->reserved_metadata ||
       sizes.kept_peak_metadata_bytes>base->layout.options.metadata_budget_bytes-base->reserved_metadata-sizes.metadata_bytes ||
       sizes.metadata_bytes>UINT64_MAX-p->sizes.metadata_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial cache exceeds the actual family remaining envelope");
    lie_cuda_qwen_serial_cache *c=calloc(1,sizeof(*c));if(!c)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original serial cache metadata");
    c->owner=p;c->sizes=sizes;c->phase=LIE_QSCACHE_IDLE;c->opener_count=c->opener_capacity=m->opener_count;c->assistant_count=m->assistant_count;
    base->reserved_metadata+=sizes.metadata_bytes;p->sizes.metadata_bytes+=sizes.metadata_bytes;p->cache=c;*out=c;
    c->keys=malloc((size_t)p->options.resources.capacity*(LIE_QSER_KEEP_SERIAL+1)*4);c->match=malloc(p->options.resources.capacity);
    if(m->opener_count)c->openers=malloc((size_t)m->opener_count*4);
    if(m->assistant_count)c->assistant=malloc((size_t)m->assistant_count*4);
    if(!c->keys || !c->match || (m->opener_count && !c->openers) || (m->assistant_count && !c->assistant))
        return poison(c,fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original serial cache keys/markers/match mask"));
    for(unsigned i=0;i<LIE_QSER_KEEP_SERIAL+1;++i)c->entries[i].ids=c->keys+(uint64_t)i*p->options.resources.capacity;
    if(m->opener_count) {
        memcpy(c->openers,m->openers,(size_t)m->opener_count*4);qsort(c->openers,m->opener_count,4,order);uint32_t n=1;
        for(uint32_t i=1;i<m->opener_count;++i)if(c->openers[i]!=c->openers[n-1])c->openers[n++]=c->openers[i];
        c->opener_count=n;
    }
    if(m->assistant_count)memcpy(c->assistant,m->assistant,(size_t)m->assistant_count*4);
    return LIE_OK;
}
static lie_status close_kept(lie_cuda_qwen_serial_kept **out,lie_error *e) {
    if(!*out)return LIE_OK;
    lie_cuda_qwen_serial_kept *s=*out;
    lie_status r=lie_cuda_qwen_serial_kept_close(&s,e);
    *out=s;
    return r;
}
static lie_status drop(lie_cuda_qwen_serial_cache *c,uint32_t at,uint32_t defer,lie_error *e) {
    lie_qser_cache_entry *q=c->entries+at;lie_cuda_qwen_serial_kept *s=q->kept;if(!s)return LIE_OK;
    if(s->pins>q->pinned) {
        if(!defer || !c->prefill || s!=c->prefill->resume || (c->deferred && c->deferred!=s))
            return fail(e,LIE_INVALID,"Original serial cache eviction retains another snapshot owner");
        if(q->pinned) {--s->pins;q->pinned=0;}c->deferred=s;q->kept=NULL;q->count=0;return LIE_OK;
    }
    TRY(lie_qser_kept_close_admit(s,q->pinned,e));
    if(q->pinned) {--s->pins;q->pinned=0;}TRY(close_kept(&q->kept,e));q->count=0;return LIE_OK;
}
static lie_status start_from(lie_cuda_qwen_serial_cache *c,uint32_t hit,lie_error *e) {
    uint32_t next[LIE_QSER_KEEP_SERIAL],count=lie_qser_cache_ancestors(c->entries,c->order,c->count,hit,next);
    /* Refuse live views/pins before deleting a branch, so its consumer remains
     * runnable. The complete decision precedes any State overwrite. */
    for(uint32_t i=0;i<c->count;++i) {uint32_t keep=0;for(uint32_t j=0;j<count;++j)keep|=c->order[i]==next[j];
        if(!keep)TRY(lie_qser_kept_close_admit(c->entries[c->order[i]].kept,c->entries[c->order[i]].pinned,e));
    }
    for(uint32_t i=0;i<c->count;++i) {uint32_t keep=0;for(uint32_t j=0;j<count;++j)keep|=c->order[i]==next[j];
        if(!keep) {TRY(drop(c,c->order[i],0,e));++c->invalidations;}
    }
    memcpy(c->order,next,(size_t)count*4);c->count=count;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_cache_clear(lie_cuda_qwen_serial_cache *c,lie_error *e) {
    TRY(checked(c,0,e));lie_cuda_qwen_serial *p=c->owner;
    if(c->phase!=LIE_QSCACHE_IDLE || c->selected || c->prefill || c->incoming || c->deferred ||
       p->sample_active || p->draft_active || p->decode_active || p->prefill_active || p->output_borrowed ||
       p->mtp_phase!=LIE_QSER_MTP_IDLE || p->finish_queued || (p->resources->active && p->resources->active!=p->resources))
        return fail(e,LIE_INVALID,"Original prefix clear retains active producers or a selected prompt");
    if(c->invalidations>UINT64_MAX-LIE_QSER_KEEP_SERIAL)return fail(e,LIE_RESOURCE_LIMIT,"Original prefix invalidation counter exhausted");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original prefix clear retains a foreign completion");
    p->cache_enter=1;lie_status r=start_from(c,UINT32_MAX,e);p->cache_enter=0;return r==LIE_OK?r:poison(c,r);
}
static lie_status begin(lie_cuda_qwen_serial_cache *c,const lie_cuda_qwen_serial_cache_prompt *w,uint32_t hit,lie_error *e) {
    lie_cuda_qwen_serial *p=c->owner;uint32_t cached=hit==UINT32_MAX?0:c->entries[hit].count,end=w->rows>1?w->rows-1:1;
    TRY(start_from(c,hit,e)); /* Original _decode invalidates before markers. */
    int64_t automatic[2];uint32_t n=0;const int64_t *points=w->points;
    if(!w->points_provided) {
        lie_cuda_qwen_serial_cache_markers m={1,sizeof(m),c->opener_count,c->assistant_count,c->openers,c->assistant};
        TRY(lie_qser_cache_points(&m,w->tokens,w->rows,c->match,p->options.resources.capacity,automatic,&n,e));points=automatic;
    } else n=w->point_count;
    /* prefill copies stops before returning. Filter explicit points into a
     * bounded temporary host vector, not a second retained request owner. */
    int64_t *filtered=NULL;uint32_t count=0;
    uint64_t temporary=(uint64_t)n*8;
    if(temporary>SIZE_MAX || temporary>p->resources->layout.options.metadata_budget_bytes-p->resources->reserved_metadata ||
       temporary>UINT64_MAX-p->sizes.metadata_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Original serial point-filter peak exceeds family metadata");
    p->resources->reserved_metadata+=temporary;p->sizes.metadata_bytes+=temporary;
    if(n) {filtered=malloc((size_t)temporary);if(!filtered) {
            p->resources->reserved_metadata-=temporary;p->sizes.metadata_bytes-=temporary;
            return fail(e,LIE_RESOURCE_LIMIT,"Cannot filter original serial request points");
        }
        for(uint32_t i=0;i<n;++i)if(points[i]>=(int64_t)cached+LIE_QSER_MIN_GAP && points[i]<end)filtered[count++]=points[i];}
    lie_cuda_qwen_serial_prefill_options o={.abi_version=1,.struct_bytes=sizeof(o),.rows=w->rows,.mtp=1,
        .has_keep_at=1,.keep_at=end,.stop_count=count,.emit_kept=1,.tokens=w->tokens,.stops=filtered,
        .resume=hit==UINT32_MAX?NULL:c->entries[hit].kept};
    lie_cuda_qwen_serial_prefill *f=NULL;lie_status r=lie_cuda_qwen_serial_prefill_begin(p,&o,&f,e);c->prefill=f;free(filtered);
    p->resources->reserved_metadata-=temporary;p->sizes.metadata_bytes-=temporary;
    if(r!=LIE_OK)return r;
    c->cached=cached;
    c->point=0;
    c->phase=LIE_QSCACHE_PREFILL;
    p->cache_active=1;
    ++c->lookups;if(hit!=UINT32_MAX)++c->hits;return LIE_OK;
}
lie_status lie_qser_cache_select(lie_cuda_qwen_serial_cache *c,const lie_cuda_qwen_serial_cache_prompt *w,lie_error *e) {
    TRY(checked(c,0,e));lie_cuda_qwen_serial *p=c->owner;
    if(c->phase!=LIE_QSCACHE_IDLE || c->selected || c->prefill || c->incoming || c->deferred ||
       !lie_qser_destination(p,w,sizeof(*w),_Alignof(lie_cuda_qwen_serial_cache_prompt)) || w->abi_version!=1 || w->struct_bytes!=sizeof(*w) ||
       !w->rows || w->rows>p->options.resources.capacity || w->points_provided>1 || (!w->points_provided && w->point_count) ||
       !lie_qser_destination(p,w->tokens,(size_t)w->rows*4,_Alignof(int32_t)) ||
       (w->point_count && !lie_qser_destination(p,w->points,(size_t)w->point_count*8,_Alignof(int64_t))) ||
       p->prefill || p->output_borrowed || p->active_kept || p->mtp_phase!=LIE_QSER_MTP_IDLE || p->warm_active || p->finish_queued ||
       (p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED))
        return fail(e,LIE_INVALID,"Original serial cache prompt retains consumers or has invalid metadata");
    for(uint32_t i=0;i<w->rows;++i)if(w->tokens[i]<0 || (uint32_t)w->tokens[i]>=p->compute.c->vocab)return fail(e,LIE_INVALID,"Original cached prompt token is outside the vocabulary");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE || (p->resources->active && p->resources->active!=p->resources))
        return fail(e,LIE_INVALID,"Original serial cache prompt requires retired completion/family scratch");
    if(c->lookups==UINT64_MAX || c->hits==UINT64_MAX || c->invalidations>UINT64_MAX-LIE_QSER_KEEP_SERIAL)
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial cache counters are exhausted");
    for(uint32_t i=0;i<c->count;++i) {
        lie_qser_cache_entry *q=c->entries+c->order[i];
        if(!q->kept || q->kept->borrowed || q->kept->pins!=q->pinned || q->kept->phase!=LIE_QKEPT_READY)
            return fail(e,LIE_INVALID,"Original cached prompt retains snapshot views or other owners");
    }
    c->selected_hit=lie_qser_cache_longest(c->entries,c->order,c->count,w->tokens,w->rows);
    c->selected_rows=w->rows;c->selected=1;return LIE_OK;
}
lie_status lie_qser_cache_begin_selected(lie_cuda_qwen_serial_cache *c,const lie_cuda_qwen_serial_cache_prompt *w,lie_error *e) {
    TRY(checked(c,0,e));lie_cuda_qwen_serial *p=c->owner;
    if(!c->selected || c->phase!=LIE_QSCACHE_IDLE || c->prefill || c->incoming || c->deferred ||
       !lie_qser_destination(p,w,sizeof(*w),_Alignof(lie_cuda_qwen_serial_cache_prompt)) || w->rows!=c->selected_rows)
        return fail(e,LIE_INVALID,"Original cached prefill has no exclusive selected physical prompt");
    p->cache_enter=1;lie_status r=begin(c,w,c->selected_hit,e);p->cache_enter=0;
    if(r==LIE_OK)c->selected=0;
    return r==LIE_OK?r:poison(c,r);
}
lie_status lie_cuda_qwen_serial_cache_begin(lie_cuda_qwen_serial_cache *c,const lie_cuda_qwen_serial_cache_prompt *w,lie_error *e) {
    TRY(lie_qser_cache_select(c,w,e));return lie_qser_cache_begin_selected(c,w,e);
}
static int same(const lie_qser_cache_entry *q,const int32_t *ids,uint32_t n) {return q->count==n && !memcmp(q->ids,ids,(size_t)n*4);}
static lie_status remember(lie_cuda_qwen_serial_cache *c,const int32_t *ids,uint32_t n,lie_cuda_qwen_serial_kept *s,lie_error *e) {
    if(!s || s->owner!=c->owner || s->phase!=LIE_QKEPT_READY || s->value.position!=n || !n || n>c->owner->options.resources.capacity)
        return fail(e,LIE_INVALID,"Original serial remembered prefix does not match its ready snapshot");
    if(c->remembers==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original serial cache remember counter exhausted");
    uint32_t slot=UINT32_MAX,next[LIE_QSER_KEEP_SERIAL],count=0;
    for(uint32_t i=0;i<c->count;++i)if(c->entries[c->order[i]].kept==s) {
        if(!same(c->entries+c->order[i],ids,n))return fail(e,LIE_INVALID,"Original kept State is already owned under another prefix");
        slot=c->order[i];
    }
    if(slot==UINT32_MAX) {
        for(uint32_t i=0;i<LIE_QSER_KEEP_SERIAL+1;++i)if(!c->entries[i].kept) {slot=i;break;}
        if(slot==UINT32_MAX || s->pins==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original serial cache has no finite inflight key/pin slot");
        lie_qser_cache_entry *q=c->entries+slot;memcpy(q->ids,ids,(size_t)n*4);q->kept=s;q->count=n;q->pinned=1;++s->pins;
        if(c->incoming==s)c->incoming=NULL;
    }
    uint32_t selected[LIE_QSER_KEEP_SERIAL],length=0;
    for(uint32_t i=0;i<c->count;++i)if(!same(c->entries+c->order[i],ids,n))selected[length++]=c->order[i];
    uint32_t first=length>LIE_QSER_KEEP_SERIAL-1?length-(LIE_QSER_KEEP_SERIAL-1):0;
    for(uint32_t i=first;i<length;++i)next[count++]=selected[i];
    next[count++]=slot;
    for(uint32_t i=0;i<c->count;++i) {uint32_t keep=0;for(uint32_t j=0;j<count;++j)keep|=c->order[i]==next[j];if(!keep)TRY(drop(c,c->order[i],1,e));}
    memcpy(c->order,next,(size_t)count*4);c->count=count;++c->remembers;return LIE_OK;
}
static lie_status progress(lie_cuda_qwen_serial_cache *c,lie_error *e) {
    if(c->phase!=LIE_QSCACHE_PREFILL)return LIE_OK;
    lie_cuda_qwen_serial_prefill_status state;
    TRY(lie_cuda_qwen_serial_prefill_snapshot(c->prefill,&state,e));
    if(state.phase==LIE_QPREF_KEEP) {
        lie_cuda_qwen_serial_kept *s=NULL;uint32_t point=0;TRY(lie_cuda_qwen_serial_prefill_kept_take(c->prefill,&s,&point,e));
        c->incoming=s;c->point=point;return remember(c,c->prefill->tokens,point,s,e);
    }
    if(state.phase==LIE_QPREF_READY) {c->phase=LIE_QSCACHE_READY;return LIE_OK;}
    return lie_cuda_qwen_serial_prefill_step(c->prefill,e);
}
lie_status lie_cuda_qwen_serial_cache_step(lie_cuda_qwen_serial_cache *c,lie_error *e) {
    TRY(checked(c,0,e));c->owner->cache_enter=1;lie_status r=progress(c,e);c->owner->cache_enter=0;return r==LIE_OK?r:poison(c,r);
}
lie_status lie_cuda_qwen_serial_cache_output_get(lie_cuda_qwen_serial_cache *c,lie_cuda_qwen_serial_prefill_output *out,lie_error *e) {
    TRY(checked(c,0,e));
    if(c->phase!=LIE_QSCACHE_READY || !lie_qser_destination(c->owner,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_prefill_output)))
        return fail(e,LIE_INVALID,"Original serial cached prefill output is unfinished or aliased");
    c->owner->cache_enter=1;lie_status r=lie_cuda_qwen_serial_prefill_output_get(c->prefill,out,e);c->owner->cache_enter=0;
    if(r==LIE_OK)c->phase=LIE_QSCACHE_BORROWED;
    return r;
}
lie_status lie_cuda_qwen_serial_cache_output_retire(lie_cuda_qwen_serial_cache *c,lie_cuda_completion_ticket point,uint32_t *ready,lie_error *e) {
    TRY(checked(c,0,e));
    if(c->phase!=LIE_QSCACHE_BORROWED || !lie_qser_destination(c->owner,ready,sizeof(*ready),_Alignof(uint32_t)))
        return fail(e,LIE_INVALID,"Original serial cached prefill has no retained first-token consumer");
    c->owner->cache_enter=1;uint32_t done=0;lie_status r=lie_cuda_qwen_serial_prefill_output_retire(c->prefill,point,&done,e);
    if(r==LIE_OK && done) {
        r=remember(c,c->prefill->tokens,c->prefill->options.keep_at,c->prefill->saved,e);
        if(r==LIE_OK) {c->phase=LIE_QSCACHE_DONE;c->owner->cache_active=0;}
    }
    c->owner->cache_enter=0;if(r!=LIE_OK)return !done && r==LIE_INVALID?r:poison(c,r);*ready=done;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_cache_release(lie_cuda_qwen_serial_cache *c,lie_error *e) {
    TRY(checked(c,0,e));if(c->phase!=LIE_QSCACHE_DONE)return fail(e,LIE_INVALID,"Original serial cached prefill is not done");
    lie_cuda_qwen_serial_prefill *f=c->prefill;lie_status r=lie_cuda_qwen_serial_prefill_close(&f,e);c->prefill=f;
    if(r!=LIE_OK)return r==LIE_INVALID?r:poison(c,r);
    r=close_kept(&c->deferred,e);if(r!=LIE_OK)return poison(c,r);c->phase=LIE_QSCACHE_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_cache_snapshot(lie_cuda_qwen_serial_cache *c,lie_cuda_qwen_serial_cache_status *out,lie_error *e) {
    TRY(checked(c,1,e));lie_cuda_qwen_serial *p=c->owner;
    if(!lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_cache_status)))return fail(e,LIE_INVALID,"Invalid original serial cache status destination");
    *out=(lie_cuda_qwen_serial_cache_status){.phase=p->phase==LIE_QSER_FAILED?LIE_QSCACHE_FAILED:c->phase,
        .entries=c->count,.cached=c->cached,.point=c->point,.prefill=c->prefill!=NULL,.poll_required=p->phase==LIE_QSER_STAGE || p->mtp_phase==LIE_QSER_MTP_STAGE,
        .closing=c->closing,.deferred=c->deferred!=NULL,.lookups=c->lookups,.hits=c->hits,.remembers=c->remembers,.invalidations=c->invalidations,.metadata_bytes=c->sizes.metadata_bytes};return LIE_OK;
}
lie_status lie_cuda_qwen_serial_cache_abort(lie_cuda_qwen_serial_cache *c,lie_error *e) {
    TRY(checked(c,1,e));
    if(c->prefill)TRY(lie_cuda_qwen_serial_prefill_abort(c->prefill,e));else TRY(lie_cuda_qwen_serial_abort(c->owner,e));
    c->phase=LIE_QSCACHE_FAILED;c->owner->cache_active=0;return LIE_OK;
}
static uint32_t prefill_pins(lie_cuda_qwen_serial_cache *c,lie_cuda_qwen_serial_kept *s) {
    if(!c->prefill)return 0;
    lie_cuda_qwen_serial_prefill *f=c->prefill;
    return (f->resume==s?f->resume_pinned:0)+(f->saved==s?f->saved_pinned:0);
}
lie_status lie_cuda_qwen_serial_cache_close(lie_cuda_qwen_serial_cache **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original serial cache handle");
    lie_cuda_qwen_serial_cache *c=*out;
    if(!c)return LIE_OK;
    TRY(checked(c,1,e));lie_cuda_qwen_serial *p=c->owner;
    if(!lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_cache *)) ||
       (c->prefill && !(p->phase==LIE_QSER_FAILED && p->drained)))
        return fail(e,LIE_INVALID,"Release/abort original cached prefill consumers before cache close");
    for(uint32_t i=0;i<LIE_QSER_KEEP_SERIAL+1;++i)if(c->entries[i].kept)
        TRY(lie_qser_kept_close_admit(c->entries[i].kept,c->entries[i].pinned+prefill_pins(c,c->entries[i].kept),e));
    if(c->incoming)TRY(lie_qser_kept_close_admit(c->incoming,prefill_pins(c,c->incoming),e));
    if(c->deferred)TRY(lie_qser_kept_close_admit(c->deferred,prefill_pins(c,c->deferred),e));
    c->closing=1;
    if(c->prefill) {lie_cuda_qwen_serial_prefill *f=c->prefill;lie_status r=lie_cuda_qwen_serial_prefill_close(&f,e);c->prefill=f;TRY(r);}
    TRY(close_kept(&c->incoming,e));TRY(close_kept(&c->deferred,e));
    for(uint32_t i=0;i<LIE_QSER_KEEP_SERIAL+1;++i)TRY(drop(c,i,0,e));
    p->resources->reserved_metadata-=c->sizes.metadata_bytes;p->sizes.metadata_bytes-=c->sizes.metadata_bytes;
    p->cache=NULL;p->cache_active=0;free(c->keys);free(c->match);free(c->openers);free(c->assistant);free(c);*out=NULL;return LIE_OK;
}
