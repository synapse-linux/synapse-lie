/* SPDX-License-Identifier: MIT */
/* Original Engine.sample/sample_draft and absorb/draft control, not _draft_all. */
#include "cuda_qwen_serial_internal.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static lie_status result(cudaError_t r,lie_error *e) {return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {if(!a || !b || !n || !m)return 0;uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;}
static lie_status checked(lie_cuda_qwen_serial_draft *d,uint32_t failed,lie_error *e) {
    if(!d || !d->owner)return fail(e,LIE_INVALID,"Missing original serial draft owner");
    lie_cuda_qwen_serial *p=d->owner;
    TRY(lie_qser_owner(p,1,e));
    if(p->draft!=d || p->draft_enter || p->sample_enter || p->cache_enter || p->prefill_enter)
        return fail(e,LIE_INVALID,"Original serial draft is detached or reentered");
    p->draft_enter=1;lie_status r=lie_qser_owner(p,failed,e);p->draft_enter=0;if(r!=LIE_OK)return r;
    if(!failed && (d->phase==LIE_QSD_FAILED || d->closing))return fail(e,LIE_BACKEND_FAILED,"Original serial draft is poisoned or closing");
    return LIE_OK;
}
static lie_status poison(lie_cuda_qwen_serial_draft *d,lie_status r) {d->phase=LIE_QSD_FAILED;return lie_qser_poison(d->owner,r);}
static void source_release(lie_cuda_qwen_serial_draft *d) {
    if(d->prefill) {--d->prefill->draft_pins;d->prefill=NULL;}d->source_pending=0;
}
static lie_status prepare(lie_cuda_qwen_serial_draft *d,lie_error *e) {
    lie_cuda_qwen_serial *p=d->owner;const lie_draft_sampling *sampling=&d->main->options.sampling;
    if(!p->options.resources.depth)return LIE_OK; /* Original count0 absorb only. */
    if(d->mapped && d->options.confidence>0) {
        lie_qss_reservation held={0,(uint64_t)d->columns*8,0};
        TRY(lie_qser_reserve(p,held,e));d->map_sizes=held;void *host=NULL;
        cudaError_t r=cudaMallocHost(&host,(size_t)d->map_sizes.pinned);d->host_ids=(lie_cuda_span){host,host?d->map_sizes.pinned:0};TRY(result(r,e));
    }
    if(d->options.confidence>0) {
        TRY(lie_qser_reserve_profile(p,&d->profile,e));
        lie_draft_sampler_options s={1,sizeof(s),d->columns,p->compute.c->vocab,1,sampling,d->host_map,(size_t)d->profile.metadata};
        lie_cuda_draft_packet_options o={1,sizeof(o),s,d->profile.device,d->profile.pinned,d->profile.metadata};
        TRY(lie_cuda_draft_initial_packet_create(p->compute.memory,&o,&d->packet,e));
        lie_cuda_draft_packet_sizes z;TRY(lie_cuda_draft_packet_snapshot(d->packet,&z,e));
        return lie_qser_shrink(p,&d->profile,(lie_qss_reservation){z.device_bytes,z.pinned_bytes,z.metadata_bytes},e);
    }
    if(d->mapped) {
        const lie_cuda_qwen_draft_weights *w=lie_cuda_qwen_weights_draft(p->compute.weights);
        TRY(lie_qser_reserve_profile(p,&d->profile,e));
        lie_cuda_mapped_sample_options o={1,sizeof(o),d->columns,p->compute.c->vocab,1,sampling,w->ids,
            d->profile.device,d->profile.pinned,d->profile.metadata};
        TRY(lie_cuda_mapped_sample_create(p->compute.memory,p->compute.completion,&o,&d->mapped_sampler,e));
        lie_cuda_mapped_sample_sizes z;TRY(lie_cuda_mapped_sample_sizes_get(d->mapped_sampler,&z,e));
        return lie_qser_shrink(p,&d->profile,(lie_qss_reservation){z.device_bytes,z.pinned_bytes,z.metadata_bytes},e);
    }
    /* ALL/unmapped confidence0 uses the actual existing single sample_rows
     * profile, not an initial packet or an unnecessary duplicate workspace. */
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_draft_create(lie_cuda_qwen_serial *p,const lie_cuda_qwen_serial_draft_options *o,
    lie_cuda_qwen_serial_draft **out,lie_error *e) {
    TRY(lie_qser_owner(p,0,e));
    if(p->parent || p->draft || !p->sample || p->sample->closing || p->sample->phase==LIE_QSS_FAILED || p->sample_active ||
       p->prefill_active || p->cache_active || p->warm_active || p->mtp_phase!=LIE_QSER_MTP_IDLE || p->output_borrowed || p->finish_queued ||
       !lie_cuda_qwen_weights_mtp(p->compute.weights) || !p->mtp_tokens || p->sample->draft_holds==UINT32_MAX ||
       (p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED) ||
       !lie_qser_destination(p,o,sizeof(*o),_Alignof(lie_cuda_qwen_serial_draft_options)) || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) ||
       !isfinite(o->confidence) || o->confidence<0 || o->confidence>1 ||
       !lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_draft *)) || *out || overlap(o,sizeof(*o),out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid original serial draft construction or retained main profile");
    if(p->resources->active && p->resources->active!=p->resources)return fail(e,LIE_INVALID,"Original draft construction refuses another State's scratch");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original draft construction requires retired completion");
    const lie_cuda_qwen_draft_weights *w=lie_cuda_qwen_weights_draft(p->compute.weights);
    const uint32_t *map=NULL;uint32_t columns=0;TRY(lie_cuda_qwen_weights_draft_map_host(p->compute.weights,&map,&columns,e));
    if(!w || !columns || columns!=w->head.layout.rows || (!!map!=!!w->ids.data) ||
       (w->ids.data && w->ids.bytes<(uint64_t)columns*8) || (!map && columns!=p->compute.c->vocab))
        return fail(e,LIE_INVALID,"Original draft projection/map differs from resident head");
    lie_qss_reservation own={0,0,sizeof(lie_cuda_qwen_serial_draft)};TRY(lie_qser_reserve(p,own,e));
    lie_cuda_qwen_serial_draft *d=calloc(1,sizeof(*d));
    if(!d) {lie_qser_unreserve(p,&own);return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original serial draft metadata");}
    d->owner=p;d->main=p->sample;d->options=*o;d->phase=LIE_QSD_FAILED;d->own=own;d->columns=columns;d->mapped=map!=NULL;d->host_map=map;
    ++d->main->draft_holds;d->held=1;p->draft=d;*out=d;lie_status r=prepare(d,e);
    if(r!=LIE_OK)return poison(d,r);
    d->phase=LIE_QSD_IDLE;
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_draft_begin(lie_cuda_qwen_serial_draft *d,uint32_t count,lie_error *e) {
    TRY(checked(d,0,e));lie_cuda_qwen_serial *p=d->owner;lie_cuda_qwen_serial_sample *s=d->main;
    if(d->phase!=LIE_QSD_IDLE || d->borrowed || d->source_pending || (d->decode_holds && !p->decode_enter) || count>p->options.resources.depth || s!=p->sample || s->phase!=LIE_QSS_DONE ||
       p->sample_active || p->cache_active || p->prefill_active || p->warm_active || p->output_borrowed || p->finish_queued ||
       p->mtp_phase!=LIE_QSER_MTP_IDLE || (p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED) ||
       !s->kept || s->kept>16 || (!s->first && (s->main_ticket.owner!=p || s->main_ticket.generation!=p->generation)) ||
       (p->resources->active && p->resources->active!=p->resources))return fail(e,LIE_INVALID,"Original serial draft requires the current completed first/main result");
    lie_cuda_qwen_serial_prefill *f=s->first?s->prefill:NULL;
    if(s->first && (!f || p->prefill!=f || f->phase!=LIE_QPREF_DONE || f->draft_pins==UINT32_MAX))
        return fail(e,LIE_INVALID,"Original initial draft residual is absent or retains exhausted pins");
    uint64_t wide=(uint64_t)p->compute.c->hidden*p->compute.c->hc_streams*2;
    lie_cuda_span source=s->first?f->last_streams:lie_qcol_slice(p->compute.batch[0].b.tensors[LIE_QWB_STREAMS],0,(uint64_t)s->kept*wide);
    if(!source.data || source.bytes<(uint64_t)s->kept*wide || p->compute.mtp_drafted[0]>p->compute.mtp_positions[0])
        return fail(e,LIE_INVALID,"Original absorb source or drafted MTP length is invalid");
    uint32_t base=p->compute.mtp_positions[0]-p->compute.mtp_drafted[0];
    if(base>p->options.resources.capacity || s->kept>p->options.resources.capacity-base ||
       (count && count-1>p->options.resources.capacity-base-s->kept) || d->chains==UINT64_MAX ||
       d->picks>UINT64_MAX-count || (d->mapped && d->options.confidence>0 && !p->draft_map_ready && count && d->map_frontiers==UINT64_MAX))
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial absorb/draft exceeds capacity or counters");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original serial draft requires retired completion");
    d->frontier_generation=cs.generation;d->frontier_completed=cs.completed;d->source=source;d->keep_rows=s->kept;
    memcpy(d->kept,s->picks,(size_t)s->kept*4);d->position=(uint64_t)p->compute.positions[0]+1;d->limit=count;d->count=0;
    d->point=(lie_cuda_completion_ticket){0};d->sample_ticket=(lie_cuda_sampling_streams_ticket){0};d->source_pending=1;
    if(f) {++f->draft_pins;d->prefill=f;}d->phase=LIE_QSD_ABSORB_BEGIN;p->draft_active=1;return LIE_OK;
}
static lie_status mtp_begin(lie_cuda_qwen_serial_draft *d,uint32_t chain,lie_error *e) {
    lie_cuda_qwen_serial *p=d->owner;
    if(chain) {
        uint64_t wide=(uint64_t)p->compute.c->hidden*p->compute.c->hc_streams*2;
        uint32_t row=d->count==1?d->head_rows-1:0;
        d->source=lie_qcol_slice(d->head_streams,(uint64_t)row*wide,wide);d->kept[0]=d->tokens[d->count-1];d->source_pending=1;
    }
    uint32_t rows=chain?1:d->keep_rows;int32_t tokens[16];memcpy(tokens,d->kept,(size_t)rows*4);
    lie_cuda_qwen_serial_mtp_window w={1,sizeof(w),0,1,1,rows,
        chain?LIE_QSER_MTP_DRAFT:LIE_QSER_MTP_ABSORB,tokens,d->source};
    lie_cuda_qwen_serial_mtp_ticket t;uint32_t accepted=0;TRY(lie_cuda_qwen_serial_mtp_begin(p,&w,&t,&accepted,e));
    if(!accepted)return fail(e,LIE_BACKEND_FAILED,"Admitted original serial draft did not retain MTP forward");
    d->mtp_ticket=t;d->phase=LIE_QSD_MTP;return LIE_OK;
}
static lie_status latest(lie_cuda_qwen_serial_draft *d,lie_error *e) {
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(d->owner->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_BACKEND_FAILED,"Original draft sampler did not retire its completion");
    d->point=(lie_cuda_completion_ticket){d->owner->compute.completion,cs.generation};return LIE_OK;
}
static lie_status own_point_retire(lie_cuda_qwen_serial_draft *d,uint32_t *ready,lie_error *e) {
    TRY(lie_cuda_completion_observe(d->owner->compute.completion,d->point,ready,e));if(!*ready)return LIE_OK;
    TRY(lie_cuda_completion_retire(d->owner->compute.completion,d->point,e));d->point_owned=0;return LIE_OK;
}
static void done(lie_cuda_qwen_serial_draft *d) {++d->chains;d->phase=LIE_QSD_DONE;d->owner->draft_active=0;}
static lie_status progress(lie_cuda_qwen_serial_draft *d,lie_error *e) {
    lie_cuda_qwen_serial *p=d->owner;
    if(d->phase==LIE_QSD_ABSORB_BEGIN)return mtp_begin(d,0,e);
    if(d->phase==LIE_QSD_CHAIN_BEGIN)return mtp_begin(d,1,e);
    if(d->phase==LIE_QSD_MTP) {
        if(p->mtp_phase!=LIE_QSER_MTP_OUTPUT)return d->limit?lie_cuda_qwen_serial_mtp_step(p,e):lie_qser_mtp_step_unused(p,e);
        if(!d->limit) {
            /* Original absorb(count0/final): its last logits are unused, so
             * NO sampler/readback/end fence is invented. Keep actual source. */
            lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
            if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_BACKEND_FAILED,"Original unused absorb retains a foreign completion");
            d->frontier_generation=cs.generation;d->frontier_completed=cs.completed;
            TRY(lie_qser_mtp_discard_ordered(p,d->mtp_ticket,e));done(d);return LIE_OK;
        }
        lie_cuda_qwen_serial_mtp_output value;TRY(lie_cuda_qwen_serial_mtp_output_get(p,d->mtp_ticket,&value,e));
        if(value.logit_rows!=1 || value.vocabulary!=d->columns || !value.rows || value.prefill || !value.last_only)
            return fail(e,LIE_BACKEND_FAILED,"Original draft head output differs from resident projection");
        d->logits=value.logits;d->guard=value.guard;d->head_streams=value.streams;d->head_rows=value.rows;
        d->phase=d->mapped && d->options.confidence>0 && !p->draft_map_ready?LIE_QSD_MAP_BEGIN:LIE_QSD_PICK_BEGIN;return LIE_OK;
    }
    if(d->phase==LIE_QSD_MAP_BEGIN) {
        const lie_cuda_qwen_draft_weights *w=lie_cuda_qwen_weights_draft(p->compute.weights);
        d->phase=LIE_QSD_MAP;TRY(result(cudaMemcpyAsync(d->host_ids.data,w->ids.data,(size_t)d->host_ids.bytes,cudaMemcpyDeviceToHost,p->compute.stream),e));
        lie_status r=lie_cuda_completion_arm(p->compute.completion,&d->point,e);if(d->point.owner)d->point_owned=1;return r;
    }
    if(d->phase==LIE_QSD_MAP) {
        uint32_t ready=0;TRY(own_point_retire(d,&ready,e));if(!ready)return LIE_OK;
        /* Original lazy _draft_host = draft_ids.cpu().numpy(), ONCE per
         * engine. Catalogue already owns immutable U32 IDs; qualify that
         * cache against actual original DEVICE I64 bytes before using it. */
        const int64_t *ids=d->host_ids.data;
        for(uint32_t i=0;i<d->columns;++i)if(ids[i]<0 || (uint64_t)ids[i]>=p->compute.c->vocab || (uint32_t)ids[i]!=d->host_map[i])
            return fail(e,LIE_BACKEND_FAILED,"Original draft DEVICE map differs from retained physical HOST IDs");
        uint32_t status;memcpy(&status,p->compute.pinned.data,4);
        if(status)return fail(e,LIE_BACKEND_FAILED,"Original MTP guard rejected the lazy draft-map frontier");
        p->draft_map_ready=1;++d->map_frontiers;d->phase=LIE_QSD_PICK_BEGIN;return LIE_OK;
    }
    if(d->phase==LIE_QSD_PICK_BEGIN) {
        uint64_t position=d->position+d->count;d->phase=LIE_QSD_PICK;
        if(d->options.confidence>0) {
            const uint32_t row=0,slot=0;TRY(lie_cuda_draft_packet_submit(d->packet,d->logits,1,&row,&slot,&position,1,d->guard,e));
            lie_status r=lie_cuda_completion_arm(p->compute.completion,&d->point,e);if(d->point.owner)d->point_owned=1;return r;
        }
        d->sampler_active=1;
        if(d->mapped)return lie_cuda_mapped_sample_begin(d->mapped_sampler,d->logits,d->guard,0,position,e);
        const int32_t starts[2]={0,1};const uint32_t slot=0;
        lie_cuda_sampling_streams_args a={1,sizeof(a),1,1,1,d->logits,d->guard,starts,&slot,&position};
        return lie_cuda_sampling_streams_begin(d->main->sampler,&a,&d->sample_ticket,e);
    }
    if(d->phase==LIE_QSD_PICK) {
        uint32_t ready=0;
        if(d->options.confidence>0) {
            TRY(own_point_retire(d,&ready,e));if(!ready)return LIE_OK;
            lie_draft_pick pick;TRY(lie_cuda_draft_packet_sample_retired(d->packet,&pick,1,e));d->selected_token=pick.token;d->selected_probability=pick.probability;
        } else if(d->mapped) {
            TRY(lie_cuda_mapped_sample_observe(d->mapped_sampler,&ready,e));if(!ready)return LIE_OK;
            TRY(lie_cuda_mapped_sample_take(d->mapped_sampler,&d->selected_token,e));d->sampler_active=0;
        } else {
            TRY(lie_cuda_sampling_streams_observe(d->main->sampler,d->sample_ticket,&ready,e));if(!ready)return LIE_OK;
            TRY(lie_cuda_sampling_streams_take(d->main->sampler,d->sample_ticket,&d->selected_token,1,e));d->sampler_active=0;
        }
        TRY(latest(d,e));d->phase=LIE_QSD_RETIRE;return LIE_OK;
    }
    if(d->phase==LIE_QSD_RETIRE) {
        uint32_t ready=0;TRY(lie_cuda_qwen_serial_mtp_output_retire(p,d->mtp_ticket,d->point,&ready,e));if(!ready)return LIE_OK;
        source_release(d);++d->picks;
        uint32_t low=d->options.confidence>0 && d->selected_probability<d->options.confidence;
        if(low && d->count) {done(d);return LIE_OK;} /* Stop BEFORE later low append. */
        d->tokens[d->count++]=d->selected_token; /* First is always retained. */
        if(low || d->count==d->limit) {done(d);return LIE_OK;}
        d->sample_ticket=(lie_cuda_sampling_streams_ticket){0};d->point=(lie_cuda_completion_ticket){0};d->phase=LIE_QSD_CHAIN_BEGIN;return LIE_OK;
    }
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_draft_step(lie_cuda_qwen_serial_draft *d,lie_error *e) {
    TRY(checked(d,0,e));d->owner->draft_enter=1;lie_status r=progress(d,e);d->owner->draft_enter=0;return r==LIE_OK?r:poison(d,r);
}
lie_status lie_cuda_qwen_serial_draft_result_get(lie_cuda_qwen_serial_draft *d,lie_cuda_qwen_serial_draft_result *out,lie_error *e) {
    TRY(checked(d,0,e));
    if(d->phase!=LIE_QSD_DONE || d->borrowed || !lie_qser_destination(d->owner,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_draft_result)))
        return fail(e,LIE_INVALID,"Original serial draft result is unfinished, borrowed or aliased");
    *out=(lie_cuda_qwen_serial_draft_result){d->count,d->source_pending,d->tokens,d->point};d->borrowed=1;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_draft_release(lie_cuda_qwen_serial_draft *d,lie_error *e) {
    TRY(checked(d,1,e));
    if(d->phase!=LIE_QSD_DONE && !(d->phase==LIE_QSD_FAILED && d->borrowed))return fail(e,LIE_INVALID,"Original draft result is not releasable");
    d->borrowed=0;if(d->phase==LIE_QSD_DONE)d->phase=LIE_QSD_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_draft_source_retire(lie_cuda_qwen_serial_draft *d,lie_cuda_completion_ticket point,uint32_t *ready,lie_error *e) {
    TRY(checked(d,0,e));
    if(!d->source_pending || d->limit || (d->phase!=LIE_QSD_DONE && d->phase!=LIE_QSD_IDLE) ||
       !lie_qser_destination(d->owner,ready,sizeof(*ready),_Alignof(uint32_t)))return fail(e,LIE_INVALID,"Original unused absorb has no retained source or valid destination");
    uint32_t done=0;TRY(lie_qser_completed(d->owner,point,d->frontier_generation,d->frontier_completed,&done,e));
    if(done)source_release(d);
    *ready=done;
    return LIE_OK;
}
lie_status lie_qser_draft_tail_detach(lie_cuda_qwen_serial_draft *d,lie_error *e) {
    TRY(checked(d,0,e));lie_cuda_qwen_serial *p=d->owner;
    if(p->parent || p->tail_pending || p->decode || d->decode_holds || d->borrowed || d->prefill || d->limit ||
       !d->source_pending || d->phase!=LIE_QSD_IDLE || d->point_owned || d->sampler_active || p->draft_active ||
       p->sample_active || p->cache_active || p->prefill_active || p->warm_active || p->output_borrowed || p->resource_borrowed ||
       p->mtp_phase!=LIE_QSER_MTP_IDLE || p->finish_queued || p->compute.batch[0].io_active || p->compute.batch[1].io_active ||
       d->source.data!=p->compute.batch[0].b.tensors[LIE_QWB_STREAMS].data ||
       d->source.bytes>(uint64_t)p->sizes.max_rows*p->compute.c->hidden*p->compute.c->hc_streams*2)
        return fail(e,LIE_INVALID,"Only a fully submitted final main-buffer absorb can transfer to the model owner");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE || (p->resources->active && p->resources->active!=p->resources))
        return fail(e,LIE_INVALID,"Original final absorb transfer retains foreign completion or scratch");
    /* This tail reads model State/main/MTP buffers only: SDK sampling/mask/
     * capture/packet allocations were retired at the original end boundary.
     * Keep its guard observable even if the next request uses the lazy twin. */
    TRY(result(cudaMemcpyAsync(p->compute.pinned.data,p->compute.batch[0].flags[0].data,4,cudaMemcpyDeviceToHost,p->compute.stream),e));
    p->tail_generation=d->frontier_generation;p->tail_completed=d->frontier_completed;p->tail_pending=1;p->drained=0;
    source_release(d);return LIE_OK;
}
lie_status lie_cuda_qwen_serial_draft_snapshot(lie_cuda_qwen_serial_draft *d,lie_cuda_qwen_serial_draft_status *out,lie_error *e) {
    TRY(checked(d,1,e));
    if(!lie_qser_destination(d->owner,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_draft_status)))return fail(e,LIE_INVALID,"Invalid original serial draft status destination");
    *out=(lie_cuda_qwen_serial_draft_status){.phase=d->owner->phase==LIE_QSER_FAILED?LIE_QSD_FAILED:d->phase,.count=d->count,.limit=d->limit,
        .keep_rows=d->keep_rows,.mapped=d->mapped,.source_pending=d->source_pending,.borrowed=d->borrowed,.poll_required=d->owner->mtp_phase==LIE_QSER_MTP_STAGE,
        .closing=d->closing,.chains=d->chains,.picks=d->picks,.map_frontiers=d->map_frontiers,
        .device_bytes=d->profile.device,.pinned_bytes=d->profile.pinned+d->map_sizes.pinned,
        .metadata_bytes=d->own.metadata+d->profile.metadata};return LIE_OK;
}
static lie_status foreign(lie_cuda_qwen_serial_draft *d,lie_error *e) {
    lie_cuda_qwen_serial *p=d->owner;
    if(p->sample_active || p->prefill_active || p->cache_active || p->warm_active || p->output_borrowed ||
       (!p->draft_active && p->mtp_phase!=LIE_QSER_MTP_IDLE) ||
       (p->resources->active && p->resources->active!=p->resources))
        return fail(e,LIE_INVALID,"Original draft teardown refuses another consumer's live work");
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_draft_abort(lie_cuda_qwen_serial_draft *d,lie_error *e) {
    TRY(checked(d,1,e));TRY(foreign(d,e));lie_cuda_qwen_serial *p=d->owner;
    if(d->mapped_sampler)TRY(lie_cuda_mapped_sample_abort(d->mapped_sampler,e));
    if(d->sampler_active && !d->mapped)TRY(lie_cuda_sampling_streams_abort(d->main->sampler,e));
    d->sampler_active=0;
    if(d->point_owned) {
        TRY(result(cudaStreamSynchronize(p->compute.stream),e));lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
        if(cs.phase!=LIE_CUDA_COMPLETION_FAILED) {uint32_t ready=0;TRY(own_point_retire(d,&ready,e));if(!ready)return fail(e,LIE_BACKEND_FAILED,"Drained original draft point is not ready");}
        d->point_owned=0;
    }
    p->draft_enter=1;lie_status r=lie_cuda_qwen_serial_abort(p,e);p->draft_enter=0;if(r!=LIE_OK)return r;
    source_release(d);d->aborted=1;d->phase=LIE_QSD_FAILED;p->draft_active=0;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_draft_close(lie_cuda_qwen_serial_draft **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original serial draft handle");
    lie_cuda_qwen_serial_draft *d=*out;
    if(!d)return LIE_OK;
    TRY(checked(d,1,e));TRY(foreign(d,e));lie_cuda_qwen_serial *p=d->owner;
    if(!lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_draft *)) || d->borrowed || d->decode_holds ||
       (d->phase!=LIE_QSD_IDLE && d->phase!=LIE_QSD_DONE && d->phase!=LIE_QSD_FAILED))
        return fail(e,LIE_INVALID,"Original serial draft close retains active work or result loan");
    if(d->phase!=LIE_QSD_FAILED && p->phase!=LIE_QSER_FAILED) {
        lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
        if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original serial draft close retains a foreign completion");
    }
    if((d->phase==LIE_QSD_FAILED || p->phase==LIE_QSER_FAILED) && !d->aborted)TRY(lie_cuda_qwen_serial_draft_abort(d,e));
    if(d->source_pending) {
        lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
        if(cs.phase!=LIE_CUDA_COMPLETION_IDLE || p->mtp_phase!=LIE_QSER_MTP_IDLE)return fail(e,LIE_INVALID,"Original unused absorb close retains foreign completion or MTP work");
        /* Cold shutdown only. No hot frontier or timer change for final absorb. */
        TRY(result(cudaStreamSynchronize(p->compute.stream),e));source_release(d);
    }
    d->closing=1;TRY(lie_cuda_draft_packet_close_retired(&d->packet,e));TRY(lie_cuda_mapped_sample_close(&d->mapped_sampler,e));
    lie_qser_unreserve(p,&d->profile);
    if(d->host_ids.data) {TRY(result(cudaFreeHost(d->host_ids.data),e));d->host_ids=(lie_cuda_span){0};}lie_qser_unreserve(p,&d->map_sizes);
    if(d->held) {--d->main->draft_holds;d->held=0;}
    lie_qser_unreserve(p,&d->own);p->draft=NULL;p->draft_active=0;free(d);*out=NULL;return LIE_OK;
}
