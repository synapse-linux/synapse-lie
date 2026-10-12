/* SPDX-License-Identifier: MIT */
/* TensorFold17c73e18 State.snapshot/restore/copy_prefix, forward.cut_snapshot
 * and cuda.prefixes ownership/order, selected world1 text path. Upstream MIT
 * notice: third_party/TensorFold-LICENSE. C17 submits existing GPU operators;
 * snapshots contain no CPU neural arithmetic and no copied KV payload. */
#include "cuda_qwen_collective_internal.h"
#include "lie/cuda_qwen_cache_prefix.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
static lie_status result(cudaError_t r,lie_error *e) {
    return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));
}
static lie_status copy(lie_cuda_qwen_collective *p,lie_cuda_span dst,lie_cuda_span src,uint64_t bytes,lie_error *e) {
    if(!bytes)return LIE_OK;
    if(!dst.data || !src.data || bytes>dst.bytes || bytes>src.bytes)
        return fail(e,LIE_INVALID,"Original State copy exceeds its typed prefix");
    return result(cudaMemcpyAsync(dst.data,src.data,(size_t)bytes,cudaMemcpyDeviceToDevice,p->stream),e);
}
lie_status lie_qcol_prefix_check(lie_cuda_qwen_collective *p,lie_error *e) {
    if(p->prefix_cleanup_status!=LIE_OK && e)*e=p->prefix_cleanup_error;
    return p->prefix_cleanup_status;
}
static lie_status garbage(lie_cuda_qwen_collective *p,lie_error *e) {
    lie_qcol_snapshot **link=&p->snapshots;
    while(*link) {
        lie_qcol_snapshot *s=*link;
        if(s->refs){link=&s->next;continue;}
        /* Ordered retirement preserves prior DEVICE readers. On partial
         * failure the object and each unretired allocation remain owned. */
        TRY(lie_qcol_retire(p,&s->rec,e));TRY(lie_qcol_retire(p,&s->conv,e));
        TRY(lie_qcol_retire(p,&s->ple_tail,e));TRY(lie_qcol_retire(p,&s->tail,e));
        p->sizes.device_bytes-=s->device_bytes;p->sizes.metadata_bytes-=sizeof(*s);
        *link=s->next;free(s);
    }
    return LIE_OK;
}
static void unref(lie_qcol_snapshot *s) {if(s && s->refs)--s->refs;}
static lie_status refs(lie_cuda_qwen_collective *p,lie_error *e) {
    uint32_t slots[LIE_QCOL_KEPT];for(uint32_t i=0;i<p->prefix_count;++i)slots[i]=p->prefixes[i].slot;
    return lie_qwen_request_policy_set_kept(p->policy,slots,p->prefix_count,e);
}
lie_status lie_qcol_prefix_forget(lie_cuda_qwen_collective *p,uint32_t slot,lie_error *e) {
    lie_qcol_prefix_drop(p,slot);TRY(lie_qcol_prefix_check(p,e));return refs(p,e);
}
static void remove_entry(lie_cuda_qwen_collective *p,uint32_t at) {
    lie_qcol_prefix v=p->prefixes[at];unref(v.snapshot);
    p->sizes.metadata_bytes-=(uint64_t)v.count*4;free(v.ids);
    --p->prefix_count;memmove(p->prefixes+at,p->prefixes+at+1,(size_t)(p->prefix_count-at)*sizeof(v));
    p->prefixes[p->prefix_count]=(lie_qcol_prefix){0};
}
void lie_qcol_prefix_drop(lie_cuda_qwen_collective *p,uint32_t slot) {
    for(uint32_t i=0;i<p->prefix_count;)if(p->prefixes[i].slot==slot)remove_entry(p,i);else ++i;
    /* The policy already removed its ordered refs before invoking this
     * callback. Do not reenter its mutation API from an eviction callback. */
    if(p->prefix_cleanup_status==LIE_OK) {
        lie_error e={0};lie_status r=garbage(p,&e);
        if(r!=LIE_OK){p->prefix_cleanup_status=r;p->prefix_cleanup_error=e;}
    }
}
lie_status lie_qcol_prefix_release_request(lie_cuda_qwen_collective *p,uint32_t slot,lie_error *e) {
    if(p->source_prompts[slot]) {
        p->sizes.metadata_bytes-=(uint64_t)p->source_counts[slot]*4;free(p->source_prompts[slot]);p->source_prompts[slot]=NULL;
    }
    if(p->source_stops[slot]) {
        p->sizes.metadata_bytes-=(uint64_t)p->stop_allocated[slot]*4;free(p->source_stops[slot]);p->source_stops[slot]=NULL;
    }
    p->source_counts[slot]=p->stop_counts[slot]=p->stop_allocated[slot]=p->source_draft[slot]=p->cached[slot]=0;
    unref(p->checkpoints[slot]);p->checkpoints[slot]=NULL;
    return garbage(p,e);
}
uint32_t lie_qcol_prefix_stop(const lie_cuda_qwen_collective *p,uint32_t slot,uint32_t start) {
    for(uint32_t i=0;i<p->stop_counts[slot];++i)if(p->source_stops[slot][i]>start)return p->source_stops[slot][i];
    return 0;
}
static uint32_t point(const lie_cuda_qwen_collective *p,uint32_t slot,uint32_t start) {
    if(!p->source_draft[slot] || !p->source_counts[slot])return 0;
    uint32_t stop=lie_qcol_prefix_stop(p,slot,start);
    return stop?stop:p->source_counts[slot]>1?p->source_counts[slot]-1:1;
}
static lie_status snapshot_new(lie_cuda_qwen_collective *p,lie_qcol_segment piece,uint32_t row,lie_error *e) {
    const lie_cuda_qwen_slot_view *v=p->view.states+piece.slot;
    uint64_t bytes=v->rec.bytes/2+v->conv.bytes+v->ple_tail.bytes;
    if(p->sizes.slots.state.has_mtp && p->options.depth)bytes+=(uint64_t)p->c->hidden*p->c->hc_streams*2;
    if(bytes>p->options.device_budget_bytes-p->sizes.device_bytes || sizeof(lie_qcol_snapshot)>p->options.metadata_budget_bytes-p->sizes.metadata_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original kept State exceeds collective budgets");
    lie_qcol_snapshot *s=calloc(1,sizeof(*s));if(!s)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate kept State ownership");
    s->refs=1;s->slot=piece.slot;s->position=p->positions[piece.slot]+row;s->row=row;s->at=piece.at;
    s->interior=row<piece.rows;s->device_bytes=bytes;
    s->next=p->snapshots;p->snapshots=s;p->checkpoints[piece.slot]=s;
    /* Reserve all payload before the first numerical mutation, but retain
     * original lazy rec/conv allocation after the first cut's back kernel. */
    p->sizes.device_bytes+=bytes;p->sizes.metadata_bytes+=sizeof(*s);return LIE_OK;
}
lie_status lie_qcol_checkpoints_begin(lie_cuda_qwen_collective *p,lie_error *e) {
    TRY(lie_qcol_prefix_check(p,e));p->checkpoint_prepared=p->checkpoint_boundaries=0;
    lie_qcol_batch *b=p->batch+1;
    for(uint32_t i=0;i<b->count;++i) {
        lie_qcol_segment piece=b->segments[i];uint32_t k=point(p,piece.slot,p->positions[piece.slot]);
        if(p->checkpoints[piece.slot])return fail(e,LIE_INVALID,"Previous kept point has not retired");
        if(k>p->positions[piece.slot] && k<=p->positions[piece.slot]+piece.rows)
            TRY(snapshot_new(p,piece,k-p->positions[piece.slot],e));
    }
    return LIE_OK;
}
static void history(lie_cuda_qwen_collective *p,lie_qcol_snapshot *s) {
    uint32_t n=p->sizes.slots.state.history_rows;const int64_t *before=p->view.states[s->slot].history;
    const int32_t *ids=p->source_prompts[s->slot]+p->positions[s->slot];
    for(uint32_t j=0;j<n;++j){int64_t at=(int64_t)s->row-n+j;s->history[j]=at>=0?ids[at]:before[n+at];}
}
static lie_status clone(lie_cuda_qwen_collective *p,lie_cuda_span src,lie_cuda_span *dst,lie_error *e) {
    if(!src.bytes)return LIE_OK;
    TRY(lie_qcol_allocate(p,src.bytes,dst,e));
    return copy(p,*dst,src,src.bytes,e);
}
lie_status lie_qcol_checkpoints_prepare(lie_cuda_qwen_collective *p,lie_error *e) {
    if(p->checkpoint_prepared)return LIE_OK;
    lie_qcol_batch *b=p->batch+1;uint64_t wide=(uint64_t)p->c->hidden*p->c->hc_streams*2;
    for(uint32_t i=0;i<b->count;++i) {
        lie_qcol_segment piece=b->segments[i];lie_qcol_snapshot *s=p->checkpoints[piece.slot];if(!s)continue;
        uint32_t mtp=p->source_draft[s->slot] && p->options.depth && p->sizes.slots.state.has_mtp;
        s->mtp_length=mtp?p->mtp_positions[s->slot]+s->row-1:p->mtp_positions[s->slot];
        if(mtp)TRY(clone(p,lie_qcol_slice(b->b.tensors[LIE_QWB_STREAMS],(uint64_t)(piece.at+s->row-1)*wide,wide),&s->tail,e));
        if(s->interior) {
            if(s->layers!=p->sizes.slots.state.linear_layers)return fail(e,LIE_BACKEND_FAILED,"Kept DeltaNet point is incomplete");
            TRY(clone(p,p->view.states[s->slot].ple_tail,&s->ple_tail,e));history(p,s);
            if(p->c->ple_count) {
                lie_cuda_span rows=lie_qcol_slice(b->b.tensors[LIE_QWB_PLE_NROW],(uint64_t)piece.at*wide,(uint64_t)s->row*wide);
                TRY(lie_qcol_shift_window(p,b,s->ple_tail,s->row,rows,s->row,(uint32_t)(wide/2),(p->c->ple_kernel-1)*p->c->ngram_size,(uint32_t)(wide/2),e));
            }
            s->prepared=1;
        }
    }
    p->checkpoint_prepared=1;return LIE_OK;
}
lie_status lie_qcol_checkpoints_boundary(lie_cuda_qwen_collective *p,lie_error *e) {
    if(p->checkpoint_boundaries)return LIE_OK;
    for(uint32_t i=0;i<p->batch[1].count;++i) {
        lie_qcol_snapshot *s=p->checkpoints[p->batch[1].segments[i].slot];if(!s || s->interior)continue;
        const lie_cuda_qwen_slot_view *v=p->view.states+s->slot;
        uint32_t bank=p->slots->states[s->slot].cur[0];
        for(uint32_t li=0;li<p->sizes.slots.state.linear_layers;++li)
            if(p->slots->states[s->slot].cur[li]!=bank)return fail(e,LIE_BACKEND_FAILED,"DeltaNet layers are out of step at State.snapshot");
        /* A boundary follows commit, unlike cut_snapshot. Only one recurrent
         * bank is cloned; speculative MTP rows are excluded by the point's
         * previously computed mtp_length. KV caches remain in their State. */
        TRY(clone(p,lie_qcol_slice(v->rec,(uint64_t)bank*(v->rec.bytes/2),v->rec.bytes/2),&s->rec,e));
        TRY(clone(p,v->conv,&s->conv,e));TRY(clone(p,v->ple_tail,&s->ple_tail,e));history(p,s);
        s->prepared=1;
    }
    p->checkpoint_boundaries=1;return LIE_OK;
}
static lie_status busy(lie_cuda_qwen_collective *p,uint32_t slot,uint32_t *out,lie_error *e) {
    lie_qwen_request_slot_status status;TRY(lie_qwen_request_policy_slot(p->policy,slot,&status,e));
    *out=status.phase==LIE_QWEN_REQUEST_SLOT_LIVE || status.phase==LIE_QWEN_REQUEST_SLOT_FILLING;return LIE_OK;
}
static uint32_t has_slot(const lie_cuda_qwen_collective *p,uint32_t slot) {
    for(uint32_t i=0;i<p->prefix_count;++i)if(p->prefixes[i].slot==slot)return 1;
    return 0;
}
static lie_status remember(lie_cuda_qwen_collective *p,lie_qcol_snapshot *s,uint32_t slot,const int32_t *prefix,lie_error *e) {
    uint32_t n=s->position,gone[LIE_QCOL_KEPT+1],gn=0;
    if(!s->prepared || !prefix)return fail(e,LIE_INVALID,"Cannot remember an unfinished kept State");
    if((uint64_t)n*4>p->options.metadata_budget_bytes-p->sizes.metadata_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Kept prompt IDs exceed collective metadata budget");
    int32_t *ids=malloc((size_t)n*4);if(!ids)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate remembered prompt IDs");
    memcpy(ids,prefix,(size_t)n*4);p->sizes.metadata_bytes+=(uint64_t)n*4;
    for(uint32_t i=0;i<p->prefix_count;) {
        lie_qcol_prefix *k=p->prefixes+i;
        if(k->count==n && !memcmp(k->ids,ids,(size_t)n*4)){gone[gn++]=k->slot;remove_entry(p,i);}else ++i;
    }
    if(p->prefix_count==LIE_QCOL_KEPT){gone[gn++]=p->prefixes[0].slot;remove_entry(p,0);}
    ++s->refs;p->prefixes[p->prefix_count++]=(lie_qcol_prefix){slot,n,ids,s};TRY(refs(p,e));
    for(uint32_t i=0;i<gn;++i) {
        uint32_t at=gone[i],is_busy;TRY(busy(p,at,&is_busy,e));
        if(at!=slot && !is_busy && !has_slot(p,at)) {
            lie_qwen_request_slot_status status;TRY(lie_qwen_request_policy_slot(p->policy,at,&status,e));
            status.phase=LIE_QWEN_REQUEST_SLOT_FREE;TRY(lie_qwen_request_policy_set_slot(p->policy,at,&status,e));
        }
    }
    return LIE_OK;
}
lie_status lie_qcol_checkpoints_remember(lie_cuda_qwen_collective *p,lie_error *e) {
    for(uint32_t i=0;i<p->batch[1].count;++i) {
        uint32_t slot=p->batch[1].segments[i].slot;lie_qcol_snapshot *s=p->checkpoints[slot];if(!s)continue;
        TRY(remember(p,s,slot,p->source_prompts[slot],e));unref(s);p->checkpoints[slot]=NULL;
    }
    return garbage(p,e);
}
/* Original cache copying intentionally uses FLOOR complete pooled blocks;
 * ordinary State.resize retains CEIL blocks and is a different operation. */
static lie_status copy_prefix(lie_cuda_qwen_collective *p,uint32_t dst,uint32_t src,const lie_qcol_snapshot *s,lie_error *e) {
    const lie_cuda_qwen_slot_layout *layout=&p->sizes.slots.state;
    lie_cuda_qwen_cache_prefix_args args={
        .abi_version=LIE_CUDA_QWEN_CACHE_PREFIX_ABI,.struct_bytes=sizeof(args),
        .position=s->position,.mtp_length=s->mtp_length,.index_ratio=p->c->index_ratio,
        .source_position=p->positions[src],.source_mtp_length=p->mtp_positions[src],
        .destination_capacity=p->capacities[dst],.source_layout=layout,.destination_layout=layout,
        .source=p->view.states+src,.destination=p->view.states+dst,.stream=p->stream};
    return lie_cuda_qwen_cache_prefix_enqueue(&args,e);
}
static lie_status restore(lie_cuda_qwen_collective *p,uint32_t slot,const lie_qcol_snapshot *s,lie_error *e) {
    lie_cuda_qwen_slot_view *v=p->slots->views+slot;
    if(s->position>p->capacities[slot] || s->mtp_length>p->capacities[slot])return fail(e,LIE_INVALID,"Kept State exceeds restored capacity");
    /* Remove the prior held rows: State.restore resets ple_last and drafted
     * metadata, never replays an old decode chain into restored rec[0]. */
    TRY(lie_qcol_replay_drop(p,slot,e));
    TRY(lie_pending_rows_remove(p->view.gdn.core,slot+1,1,e));TRY(lie_pending_rows_add(p->view.gdn.core,slot+1,e));
    TRY(copy(p,lie_qcol_slice(v->rec,0,v->rec.bytes/2),s->rec,s->rec.bytes,e));
    memset(p->slots->states[slot].cur,0,sizeof(p->slots->states[slot].cur));
    TRY(copy(p,v->conv,s->conv,s->conv.bytes,e));TRY(copy(p,v->ple_tail,s->ple_tail,s->ple_tail.bytes,e));
    if(p->sizes.slots.state.history_rows)memcpy(p->slots->states[slot].history,s->history,(size_t)p->sizes.slots.state.history_rows*8);
    TRY(lie_qcol_fill(v->pos,s->position,4,p->stream,e));TRY(lie_qcol_fill(v->rope_delta,0,4,p->stream,e));
    TRY(lie_qcol_fill(v->mtp_pos,s->mtp_length,4,p->stream,e));
    p->pending_kept[slot]=p->mtp_drafted[slot]=0;return LIE_OK;
}
static lie_status best(lie_cuda_qwen_collective *p,const int32_t *prompt,uint32_t n,uint32_t exclude_busy,uint32_t *out,lie_error *e) {
    uint32_t found=UINT32_MAX,length=0;
    for(uint32_t i=0;i<p->prefix_count;++i) {
        lie_qcol_prefix *k=p->prefixes+i;uint32_t is_busy=0;if(exclude_busy)TRY(busy(p,k->slot,&is_busy,e));
        if(!is_busy && k->count<n && k->count>length && !memcmp(k->ids,prompt,(size_t)k->count*4)){found=i;length=k->count;}
    }
    *out=found;return LIE_OK;
}
static uint32_t longer(const lie_cuda_qwen_collective *p,uint32_t at) {
    const lie_qcol_prefix *k=p->prefixes+at;
    for(uint32_t i=0;i<p->prefix_count;++i)if(p->prefixes[i].slot==k->slot && p->prefixes[i].count>k->count)return 1;
    return 0;
}
/* Python prefixes.slot_for returns a failed fork's spare to free, then
 * force-shrinks it before propagating the exception. Keep the protected
 * snapshot borrowed until that rollback has finished. */
static lie_status fork_failed(lie_cuda_qwen_collective *p,uint32_t spare,
    lie_qcol_snapshot *snap,lie_status cause,lie_error *e) {
    lie_error original=e?*e:(lie_error){0};
    lie_qwen_request_slot_status free_slot={.phase=LIE_QWEN_REQUEST_SLOT_FREE};
    lie_status cleanup=lie_qwen_request_policy_set_slot(p->policy,spare,&free_slot,e);
    if(cleanup==LIE_OK)cleanup=lie_qwen_request_policy_shrink(p->policy,spare,1,e);
    unref(snap);
    if(cleanup!=LIE_OK)return cleanup;
    if(e)*e=original;
    return cause;
}
static lie_status slot_for(lie_cuda_qwen_collective *p,const lie_cuda_qwen_text_request *request,uint32_t *out,lie_qcol_snapshot **resume,lie_error *e) {
    uint32_t b=UINT32_MAX;lie_qwen_request_policy_status policy;TRY(lie_qwen_request_policy_snapshot(p->policy,&policy,e));
    if(request->draft)TRY(best(p,request->prompt,request->prompt_rows,0,&b,e));
    if(b!=UINT32_MAX) {
        uint32_t is_busy;TRY(busy(p,p->prefixes[b].slot,&is_busy,e));
        if(is_busy || longer(p,b)) {
            if(policy.free_slots) {
                /* Retain the selected entry before grow: eviction compacts
                 * kept entries, and the snapshot/IDs stay protected. */
                uint32_t source=p->prefixes[b].slot,spare;lie_qcol_snapshot *snap=p->prefixes[b].snapshot;++snap->refs;
                lie_status r=lie_qwen_request_policy_acquire(p->policy,&spare,e);
                if(r!=LIE_OK){unref(snap);return r;}
                uint32_t fits;
                r=lie_qwen_request_policy_grow(p->policy,spare,(uint64_t)request->prompt_rows+p->options.depth+2u,0,source,&fits,e);
                if(r!=LIE_OK)return fork_failed(p,spare,snap,r,e);
                r=lie_qcol_prefix_check(p,e);if(r!=LIE_OK)return fork_failed(p,spare,snap,r,e);
                if(fits){r=copy_prefix(p,spare,source,snap,e);
                    if(r!=LIE_OK)return fork_failed(p,spare,snap,r,e);
                    *out=spare;*resume=snap;return LIE_OK;}
                lie_qwen_request_slot_status free_slot={.phase=LIE_QWEN_REQUEST_SLOT_FREE};
                r=lie_qwen_request_policy_set_slot(p->policy,spare,&free_slot,e);unref(snap);
                if(r!=LIE_OK)return r;
            }
            /* prefixes.slot_for recomputes an idle best even when no spare
             * exists. Reusing the busy best would consume a live State. */
            TRY(best(p,request->prompt,request->prompt_rows,1,&b,e));TRY(lie_qwen_request_policy_snapshot(p->policy,&policy,e));
            if(b!=UINT32_MAX && policy.free_slots && longer(p,b))b=UINT32_MAX;
        }
    }
    if(b!=UINT32_MAX) {
        lie_qcol_prefix selected=p->prefixes[b];++selected.snapshot->refs;
        for(uint32_t i=0;i<p->prefix_count;) {
            lie_qcol_prefix *k=p->prefixes+i;
            if(k->slot==selected.slot && (k->count>selected.count || memcmp(k->ids,selected.ids,(size_t)k->count*4)))remove_entry(p,i);else ++i;
        }
        TRY(refs(p,e));*out=selected.slot;*resume=selected.snapshot;return LIE_OK;
    }
    TRY(lie_qwen_request_policy_snapshot(p->policy,&policy,e));
    if(!policy.free_slots) {
        uint32_t idle=UINT32_MAX;
        for(uint32_t i=0;i<p->prefix_count;++i){uint32_t is_busy;TRY(busy(p,p->prefixes[i].slot,&is_busy,e));if(!is_busy){idle=p->prefixes[i].slot;break;}}
        if(idle==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"No free original prefix State");
        lie_qcol_prefix_drop(p,idle);TRY(lie_qcol_prefix_check(p,e));TRY(refs(p,e));
        lie_qwen_request_slot_status free_slot={.phase=LIE_QWEN_REQUEST_SLOT_FREE};TRY(lie_qwen_request_policy_set_slot(p->policy,idle,&free_slot,e));
    }
    *resume=NULL;return lie_qwen_request_policy_acquire(p->policy,out,e);
}
static int compare_points(const void *a,const void *b) {uint32_t x=*(const uint32_t *)a,y=*(const uint32_t *)b;return (x>y)-(x<y);}
static int aliases(const void *a,size_t n,const void *b,size_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;}
lie_status lie_cuda_qwen_collective_admit_text(lie_cuda_qwen_collective *p,const lie_cuda_qwen_text_request *request,
    uint32_t *out,uint32_t *limit,uint32_t *cached,uint32_t *accepted,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));TRY(lie_qcol_prefix_check(p,e));
    if(p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p) || !request || request->abi_version!=1 || request->struct_bytes!=sizeof(*request) ||
       !request->prompt || !request->prompt_rows || request->draft>1 || (request->point_count && !request->points) ||
       !out || !limit || !cached || !accepted)return fail(e,LIE_INVALID,"Invalid original text request admission");
    uint32_t *outputs[]={out,limit,cached,accepted};
    for(uint32_t i=0;i<4;++i) {
        if((uintptr_t)outputs[i]%4 || aliases(outputs[i],4,p,sizeof(*p)) || aliases(outputs[i],4,request,sizeof(*request)) ||
           aliases(outputs[i],4,request->prompt,(uint64_t)request->prompt_rows*4) || (request->point_count && aliases(outputs[i],4,request->points,(uint64_t)request->point_count*4)))
            return fail(e,LIE_INVALID,"Text admission outputs overlap owned or borrowed metadata");
        for(uint32_t j=0;j<i;++j)if(aliases(outputs[i],4,outputs[j],4))return fail(e,LIE_INVALID,"Text admission outputs alias");
    }
    uint32_t count;TRY(lie_qwen_request_policy_output_limit(p->options.capacity,request->prompt_rows,p->options.depth,request->requested_outputs,&count,e));
    for(uint32_t i=0;i<request->prompt_rows;++i)if(request->prompt[i]<0 || (uint32_t)request->prompt[i]>=p->c->vocab)return fail(e,LIE_INVALID,"Text request token is outside vocabulary");
    if(p->next_stream_id==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original request ID exhausted");
    uint32_t live_count=0;
    for(uint32_t i=0;i<p->options.slots;++i){lie_qwen_request_slot_status s;TRY(lie_qwen_request_policy_slot(p->policy,i,&s,e));
        live_count+=s.phase==LIE_QWEN_REQUEST_SLOT_LIVE || s.phase==LIE_QWEN_REQUEST_SLOT_FILLING;
        if(s.phase==LIE_QWEN_REQUEST_SLOT_LIVE && s.waiting){*accepted=0;return LIE_OK;}}
    if(live_count==p->options.slots){*accepted=0;return LIE_OK;}
    uint64_t metadata=((uint64_t)request->prompt_rows+request->point_count)*4;
    if(metadata>p->options.metadata_budget_bytes-p->sizes.metadata_bytes || metadata>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Immutable prompt and points exceed collective metadata budget");
    int32_t *prompt=malloc((size_t)request->prompt_rows*4);uint32_t *points=request->point_count?malloc((size_t)request->point_count*4):NULL;
    if(!prompt || (request->point_count && !points)){free(prompt);free(points);return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate immutable text request");}
    memcpy(prompt,request->prompt,(size_t)request->prompt_rows*4);
    if(points){memcpy(points,request->points,(size_t)request->point_count*4);qsort(points,request->point_count,4,compare_points);}
    p->sizes.metadata_bytes+=metadata;
    uint32_t slot;lie_qcol_snapshot *resume=NULL;p->phase=LIE_QCOL_FAILED;
    lie_status r=slot_for(p,request,&slot,&resume,e);
    if(r!=LIE_OK){p->sizes.metadata_bytes-=metadata;free(prompt);free(points);return r;}
    p->resume_snapshot=resume;uint32_t fits;
    r=lie_qwen_request_policy_grow(p->policy,slot,(uint64_t)request->prompt_rows+p->options.depth+2u,!live_count,UINT32_MAX,&fits,e);
    if(r!=LIE_OK){p->sizes.metadata_bytes-=metadata;free(prompt);free(points);return r;}
    r=lie_qcol_prefix_check(p,e);if(r!=LIE_OK){p->sizes.metadata_bytes-=metadata;free(prompt);free(points);return r;}
    if(!fits) {
        if(!resume){lie_qwen_request_slot_status free_slot={.phase=LIE_QWEN_REQUEST_SLOT_FREE};r=lie_qwen_request_policy_set_slot(p->policy,slot,&free_slot,e);}
        else {r=remember(p,resume,slot,prompt,e);unref(resume);p->resume_snapshot=NULL;}
        p->sizes.metadata_bytes-=metadata;free(prompt);free(points);if(r!=LIE_OK)return r;p->phase=LIE_QCOL_IDLE;*accepted=0;return LIE_OK;
    }
    r=lie_qcol_prefix_release_request(p,slot,e);if(r!=LIE_OK){p->sizes.metadata_bytes-=metadata;free(prompt);free(points);return r;}
    p->source_prompts[slot]=prompt;p->source_counts[slot]=request->prompt_rows;
    p->source_draft[slot]=request->draft;
    uint32_t begin=resume?resume->position:0,end=request->prompt_rows>1?request->prompt_rows-1:1,n=0;
    for(uint32_t i=0;i<request->point_count;++i)if(request->draft && (uint64_t)begin+256<=points[i] && points[i]<end && (!n || points[i]!=points[n-1]))points[n++]=points[i];
    /* Normalize in the admitted allocation, without a second transient copy. */
    p->source_stops[slot]=points;p->stop_counts[slot]=n;p->stop_allocated[slot]=request->point_count;
    if(resume)r=restore(p,slot,resume,e);else r=lie_qcol_state_reset(p,slot,e);
    if(r!=LIE_OK)return r;
    lie_qwen_request_slot_status filling={.phase=LIE_QWEN_REQUEST_SLOT_FILLING,.stream_id=p->next_stream_id};TRY(lie_qwen_request_policy_set_slot(p->policy,slot,&filling,e));
    ++p->next_stream_id;p->prompt_rows[slot]=request->prompt_rows;p->output_limits[slot]=count;p->cached[slot]=begin;
    p->passed[slot]=0;p->background[slot]=0;p->ended_mask&=~(1u<<slot);
    if(resume) {
        p->resume_slot=slot;p->resume_position=begin;p->resume_mtp=resume->mtp_length;p->resume_token=prompt[begin];p->resume_staged=0;
        p->resume=(lie_qcol_batch){.b=p->batch[1].b,.mtp=1};memcpy(p->resume.flags,p->batch[1].flags,sizeof(p->resume.flags));
        if(!request->draft || !p->options.depth || !p->sizes.slots.state.has_mtp)p->resume_token=-1;
        p->phase=LIE_QCOL_RESUME_STAGE;
    }else p->phase=LIE_QCOL_IDLE;
    *out=slot;*limit=count;*cached=begin;*accepted=1;return LIE_OK;
}
lie_status lie_qcol_resume_step(lie_cuda_qwen_collective *p,lie_error *e) {
    if(p->phase==LIE_QCOL_RESUME_STAGE) {
        lie_qcol_batch *b=&p->resume;
        if(!p->resume_staged) {
            TRY(lie_qcol_fill(lie_qcol_slice(b->flags[0],0,4),0,4,p->stream,e));
            if(p->resume_token>=0 && p->resume_snapshot->tail.data) {
                const lie_qcol_mtp_window window={p->resume_slot,1,&p->resume_token,p->resume_snapshot->tail};uint32_t ready;
                TRY(lie_qcol_mtp_stage(p,b,&window,1,&ready,e));if(!ready)return LIE_OK;
            }
            p->resume_staged=1;
        }
        if(b->rows) {
            TRY(lie_qcol_mtp_compute(p,b,1,0,e));++p->resume_mtp;
            TRY(lie_qcol_fill(p->view.states[p->resume_slot].mtp_pos,p->resume_mtp,4,p->stream,e));
        }
        TRY(result(cudaMemcpyAsync(p->pinned.data,b->flags[0].data,4,cudaMemcpyDeviceToHost,p->stream),e));
        TRY(lie_cuda_completion_arm(p->completion,&p->completion_ticket,e));p->phase=LIE_QCOL_RESUME_DEVICE;return LIE_OK;
    }
    uint32_t done=0;TRY(lie_cuda_completion_observe(p->completion,p->completion_ticket,&done,e));if(!done)return LIE_OK;
    TRY(lie_cuda_completion_retire(p->completion,p->completion_ticket,e));p->completion_ticket=(lie_cuda_completion_ticket){0};
    if(*(uint32_t *)p->pinned.data)return fail(e,LIE_BACKEND_FAILED,"Restored prefix MTP validation failed");
    p->positions[p->resume_slot]=p->resume_position;p->mtp_positions[p->resume_slot]=p->resume_mtp;
    unref(p->resume_snapshot);p->resume_snapshot=NULL;TRY(garbage(p,e));p->phase=LIE_QCOL_IDLE;return LIE_OK;
}
lie_status lie_qcol_prefix_close(lie_cuda_qwen_collective *p,lie_error *e) {
    for(uint32_t i=0;i<p->options.slots;++i)TRY(lie_qcol_prefix_release_request(p,i,e));
    while(p->prefix_count)remove_entry(p,0);
    unref(p->resume_snapshot);p->resume_snapshot=NULL;
    /* Checked enclosing close has drained all work and there are no external
     * snapshot consumers. Failed construction may retain an unattached ref. */
    for(lie_qcol_snapshot *s=p->snapshots;s;s=s->next)s->refs=0;
    return garbage(p,e);
}
