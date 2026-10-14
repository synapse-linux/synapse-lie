/* SPDX-License-Identifier: MIT */
/* Numerical binding of TensorFold17c73e18 MultiDecoder._draft_all.
 * keep operands are sampled token IDs, not gdn_multi.keep row indices. Numerical
 * arithmetic stays in attributed GPU operators; no CPU model forward. */
#include "cuda_qwen_collective_internal.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lie/qwen_draft_weights.h"
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r;}
static lie_status result(cudaError_t r,lie_error *e) {return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));}
static lie_status completed(lie_cuda_qwen_collective *p,lie_error *e) {
    const lie_draft_chain_result *rows;uint32_t count;
    TRY(lie_draft_chain_results(p->draft_chain,&rows,&count,e));
    for(uint32_t i=0;i<count;++i) {
        p->mtp_positions[rows[i].slot]=rows[i].mtp_len;p->mtp_drafted[rows[i].slot]=rows[i].mtp_drafted;
    }
    if(lie_draft_chain_state(p->draft_chain)==LIE_DRAFT_DONE) {p->phase=LIE_QCOL_IDLE;p->draft_active=0;p->draft_valid=1;}
    else p->phase=LIE_QCOL_DRAFT_PICKS;
    return LIE_OK;
}
lie_status lie_cuda_qwen_collective_draft_prepare(lie_cuda_qwen_collective *p,const lie_draft_sampling *sampling,uint32_t n,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    const lie_cuda_qwen_draft_weights *head=lie_cuda_qwen_weights_draft(p->weights);
    if(p->phase!=LIE_QCOL_IDLE || p->draft_packet || p->draft_map || !sampling || n!=p->options.slots || !p->draft_chain || !head ||
       !head->head.layout.rows)return fail(e,LIE_INVALID,"Invalid selected draft packet admission");
    const uint32_t *host_map=NULL;uint32_t columns=0;
    TRY(lie_cuda_qwen_weights_draft_map_host(p->weights,&host_map,&columns,e));
    if(columns!=head->head.layout.rows || (host_map!=NULL)!=(head->ids.data!=NULL) || (!host_map && columns!=p->c->vocab))
        return fail(e,LIE_INVALID,"Original HOST/DEVICE draft selection and projection differ");
    uint64_t map_bytes=host_map?(uint64_t)columns*4:0;
    if(map_bytes>p->options.metadata_budget_bytes-p->sizes.metadata_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Draft map exceeds remaining collective metadata budget");
    const uint32_t validation_map=0; /* plan checks metadata, never map payload */
    lie_cuda_draft_packet_options o={.abi_version=1,.struct_bytes=sizeof(o),
        .sampler={1,sizeof(lie_draft_sampler_options),head->head.layout.rows,p->c->vocab,n,sampling,host_map?&validation_map:NULL,
            (size_t)(p->options.metadata_budget_bytes-p->sizes.metadata_bytes-map_bytes)},
        .device_budget_bytes=p->options.device_budget_bytes-p->sizes.device_bytes,
        .pinned_budget_bytes=p->options.pinned_budget_bytes-p->sizes.pinned_bytes,
        .metadata_budget_bytes=p->options.metadata_budget_bytes-p->sizes.metadata_bytes-map_bytes};
    size_t bytes;TRY(lie_draft_sampler_plan(&o.sampler,&bytes,e));
    /* From here every allocation/query failure retains a closable owner. */
    p->phase=LIE_QCOL_FAILED;
    if(host_map) {
        p->draft_map=calloc(columns,sizeof(uint32_t));
        if(!p->draft_map)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate selected original draft vocabulary map");
        memcpy(p->draft_map,host_map,(size_t)map_bytes);
        p->sizes.metadata_bytes+=map_bytes;
    }
    o.sampler.id_map=p->draft_map;TRY(lie_cuda_draft_packet_create(p->memory,&o,&p->draft_packet,e));
    lie_cuda_draft_packet_sizes z;TRY(lie_cuda_draft_packet_snapshot(p->draft_packet,&z,e));
    p->sizes.device_bytes+=z.device_bytes;p->sizes.pinned_bytes+=z.pinned_bytes;p->sizes.metadata_bytes+=z.metadata_bytes;
    memcpy(p->draft_sampling,sampling,(size_t)n*sizeof(*sampling));
    p->phase=LIE_QCOL_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_initial_draft_prepare(lie_cuda_qwen_collective *p,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    const lie_cuda_qwen_draft_weights *head=lie_cuda_qwen_weights_draft(p->weights);
    if(p->phase!=LIE_QCOL_IDLE || p->rounds || p->next_stream_id || !p->draft_packet || p->initial_packet || p->initial_sample || !head || !p->sampler ||
       ((p->draft_map!=NULL)!=(head->ids.data!=NULL)))
        return fail(e,LIE_INVALID,"Initial drafting requires prepared original startup profiles");
    lie_cuda_draft_packet_options o={.abi_version=1,.struct_bytes=sizeof(o),
        .sampler={1,sizeof(lie_draft_sampler_options),head->head.layout.rows,p->c->vocab,p->options.slots,p->draft_sampling,p->draft_map,
            (size_t)(p->options.metadata_budget_bytes-p->sizes.metadata_bytes)},
        .device_budget_bytes=p->options.device_budget_bytes-p->sizes.device_bytes,
        .pinned_budget_bytes=p->options.pinned_budget_bytes-p->sizes.pinned_bytes,
        .metadata_budget_bytes=p->options.metadata_budget_bytes-p->sizes.metadata_bytes};
    size_t bytes;TRY(lie_draft_initial_sampler_plan(&o.sampler,&bytes,e));
    p->phase=LIE_QCOL_FAILED;
    TRY(lie_cuda_draft_initial_packet_create(p->memory,&o,&p->initial_packet,e));
    lie_cuda_draft_packet_sizes z;TRY(lie_cuda_draft_packet_snapshot(p->initial_packet,&z,e));
    p->sizes.device_bytes+=z.device_bytes;p->sizes.pinned_bytes+=z.pinned_bytes;p->sizes.metadata_bytes+=z.metadata_bytes;
    if(p->draft_map) {
        lie_cuda_mapped_sample_options mapped={1,sizeof(mapped),head->head.layout.rows,p->c->vocab,p->options.slots,p->draft_sampling,head->ids,
            p->options.device_budget_bytes-p->sizes.device_bytes,p->options.pinned_budget_bytes-p->sizes.pinned_bytes,p->options.metadata_budget_bytes-p->sizes.metadata_bytes};
        TRY(lie_cuda_mapped_sample_create(p->memory,p->completion,&mapped,&p->initial_sample,e));
        lie_cuda_mapped_sample_sizes mz;TRY(lie_cuda_mapped_sample_sizes_get(p->initial_sample,&mz,e));
        p->sizes.device_bytes+=mz.device_bytes;p->sizes.pinned_bytes+=mz.pinned_bytes;p->sizes.metadata_bytes+=mz.metadata_bytes;
    }
    /* Startup room includes both distinct original sampling paths. */
    TRY(lie_qwen_request_policy_close(&p->policy,e));TRY(lie_qcol_policy_create(p,e));
    p->phase=LIE_QCOL_IDLE;return LIE_OK;
}
static lie_status start(lie_cuda_qwen_collective *p,lie_error *e) {
    if(lie_draft_chain_state(p->draft_chain)==LIE_DRAFT_DONE) {p->draft_valid=1;return LIE_OK;}
    p->phase=LIE_QCOL_FAILED;p->draft_active=1;p->mtp.staged=0;p->mtp.serial=p->draft_initial;
    const lie_draft_chain_result *frontiers;uint32_t count;
    TRY(lie_draft_chain_results(p->draft_chain,&frontiers,&count,e));
    for(uint32_t i=0;i<count;++i)p->draft_positions[frontiers[i].slot]=frontiers[i].mtp_len;
    TRY(lie_qcol_fill(lie_qcol_slice(p->mtp.flags[0],0,4),0,4,p->stream,e));
    const lie_draft_chain_window *windows;TRY(lie_draft_chain_next(p->draft_chain,&windows,&count,e));
    for(uint32_t i=0;i<count;++i)if(p->mtp_drafted[windows[i].slot])
        TRY(lie_qcol_fill(p->view.states[windows[i].slot].mtp_pos,p->draft_positions[windows[i].slot],4,p->stream,e));
    p->phase=LIE_QCOL_DRAFT_STAGE;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_initial_draft_begin(lie_cuda_qwen_collective *p,uint32_t slot,int32_t first,uint32_t count,double confidence,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(p->phase!=LIE_QCOL_IDLE || slot>=p->options.slots || !p->initial_packet || (p->draft_map?!p->initial_sample:!p->sampler) || !p->draft_chain ||
       !p->prompt_committed || !p->absorb_complete || !p->absorb_saved || !p->prompt_lasts[slot].data ||
       !count || count>p->output_limits[slot] || first<0 || (uint32_t)first>=p->c->vocab ||
       !isfinite(confidence) || confidence<0 || confidence>1 || (p->initial_mask&(1u<<slot)))
        return fail(e,LIE_INVALID,"Initial drafting requires a retired prompt and admitted original producers");
    if(!p->sample_serial || !p->sample_valid || !p->sampling_role || !p->sampling_prompt ||
       p->samples[p->head_rows[0]+p->sampling_prompt-1].slot!=slot ||
       p->samples[p->head_rows[0]+p->sampling_prompt-1].token!=first)
        return fail(e,LIE_INVALID,"Initial draft must follow the current serial prompt sample");
    const lie_qcol_segment *ending=NULL;
    for(uint32_t i=0;i<p->batch[1].count;++i)if(p->batch[1].segments[i].slot==slot && p->batch[1].segments[i].logits)ending=p->batch[1].segments+i;
    lie_qwen_request_slot_status admitted;TRY(lie_qwen_request_policy_slot(p->policy,slot,&admitted,e));
    if(!ending || admitted.phase!=LIE_QWEN_REQUEST_SLOT_LIVE || admitted.waiting || admitted.done || p->positions[slot]!=p->prompt_rows[slot])
        return fail(e,LIE_INVALID,"Initial drafting has no current live prompt ending");
    int32_t token=first;
    lie_draft_chain_stream s={slot,1,count,0,p->capacities[slot],p->mtp_positions[slot],p->mtp_drafted[slot],p->positions[slot],&token,0,NULL};
    TRY(lie_draft_chain_begin(p->draft_chain,&s,1,confidence,e));
    p->initial_mask|=1u<<slot;p->draft_initial=1;p->draft_valid=p->initial_sample_pending=0;p->initial_confidence=confidence;
    return start(p,e);
}
lie_status lie_cuda_qwen_collective_draft_begin(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_draft_request *requests,uint32_t n,double confidence,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(p->phase!=LIE_QCOL_IDLE || !p->draft_chain || !requests || !n || n>p->options.slots ||
       !isfinite(confidence) || confidence<0 || confidence>1 || !p->rounds || p->draft_round==p->rounds || !p->batch[0].rows || !p->verify_valid)
        return fail(e,LIE_INVALID,"No retired main round is available for drafting");
    lie_draft_chain_stream streams[LIE_QCOL_SLOTS];uint32_t seen=0;
    for(uint32_t i=0;i<n;++i) {
        const lie_cuda_qwen_collective_draft_request *r=requests+i;lie_qcol_segment *segment=NULL;
        if(r->slot>=p->options.slots || (seen&(1u<<r->slot)) || r->remaining_outputs>p->output_limits[r->slot])
            return fail(e,LIE_INVALID,"Invalid or repeated draft request");
        seen|=1u<<r->slot;
        lie_qwen_request_slot_status admitted;TRY(lie_qwen_request_policy_slot(p->policy,r->slot,&admitted,e));
        if(admitted.phase!=LIE_QWEN_REQUEST_SLOT_LIVE || admitted.waiting || admitted.done || !p->pending_kept[r->slot])
            return fail(e,LIE_INVALID,"Draft request has no live kept rows");
        for(uint32_t j=0;j<p->batch[0].count;++j)if(p->batch[0].segments[j].slot==r->slot)segment=p->batch[0].segments+j;
        if(!segment || p->pending_kept[r->slot]>segment->rows)return fail(e,LIE_INVALID,"Kept draft rows do not belong to the retired window");
        const lie_cuda_qwen_collective_verified *verified=NULL;
        for(uint32_t j=0;j<p->verify_count;++j)if(p->verified[j].slot==r->slot)verified=p->verified+j;
        uint32_t rows=p->pending_kept[r->slot];int32_t *keep=p->draft_keep+(size_t)r->slot*(p->options.depth+1);
        if(!verified || verified->kept!=rows)return fail(e,LIE_INVALID,"Draft absorption requires completed original sampled tokens");
        /* MultiDecoder.round zips sampled rows here, while gdn_multi.keep's
         * row indices belong ONLY to held recurrent-state folding. For a
         * linear accepted path, verified new tokens equal sampled[:keep]. */
        memcpy(keep,verified->tokens,(size_t)rows*sizeof(*keep));
        streams[i]=(lie_draft_chain_stream){r->slot,rows,r->remaining_outputs,segment->at,p->capacities[r->slot],
            p->mtp_positions[r->slot],p->mtp_drafted[r->slot],p->positions[r->slot],keep,r->copy_count,r->copy_tokens};
    }
    TRY(lie_draft_chain_begin(p->draft_chain,streams,n,confidence,e));
    p->draft_round=p->rounds;p->draft_valid=p->draft_initial=0;
    /* All admission refusals precede submission. Retain original independent
     * cache frontiers privately until the checked completion has retired. */
    return start(p,e);
}
lie_status lie_qcol_draft_step(lie_cuda_qwen_collective *p,lie_error *e) {
    if(p->phase==LIE_QCOL_DRAFT_STAGE) {
        const lie_draft_chain_window *rows;uint32_t count;TRY(lie_draft_chain_next(p->draft_chain,&rows,&count,e));
        lie_qcol_mtp_window windows[LIE_QCOL_SLOTS];uint64_t wide=(uint64_t)p->c->hidden*p->c->hc_streams*2;
        for(uint32_t i=0;i<count;++i) {
            lie_cuda_span source=rows[i].source==LIE_DRAFT_MAIN_STREAMS?
                (p->draft_initial?p->prompt_lasts[rows[i].slot]:p->batch[0].b.tensors[LIE_QWB_STREAMS]):p->mtp.b.tensors[LIE_QWB_STREAMS];
            windows[i]=(lie_qcol_mtp_window){rows[i].slot,rows[i].rows,rows[i].tokens,
                lie_qcol_slice(source,(uint64_t)rows[i].source_row*wide,(uint64_t)rows[i].rows*wide)};
        }
        uint32_t ready;TRY(lie_qcol_mtp_stage(p,&p->mtp,windows,count,&ready,e));if(!ready)return LIE_OK;
        if(!p->draft_initial)TRY(lie_qcol_mtp_tables(p,&p->mtp,e));
        TRY(lie_qcol_mtp_compute(p,&p->mtp,1,1,e));
        TRY(lie_draft_chain_computed_begin(p->draft_chain,e));
        const lie_draft_chain_result *frontiers;uint32_t n;TRY(lie_draft_chain_results(p->draft_chain,&frontiers,&n,e));
        for(uint32_t i=0;i<n;++i)p->draft_positions[frontiers[i].slot]=frontiers[i].mtp_len;
        for(uint32_t i=0;i<count;++i)TRY(lie_qcol_fill(p->view.states[rows[i].slot].mtp_pos,p->draft_positions[rows[i].slot],4,p->stream,e));
        /* Original _draft_all: compute/advance ALL accepted MTP contexts,
         * then query copies, then pick only peers without a continuation.
         * Python's CPU index runs after enqueue, without an extra GPU wait. */
        if(!p->draft_initial && rows[0].source==LIE_DRAFT_MAIN_STREAMS)TRY(lie_qcol_requests_copies(p,rows,count,e));
        TRY(lie_draft_chain_computed_finish(p->draft_chain,e));
        p->draft_packet_pending=p->initial_sample_pending=0;
        lie_cuda_draft_packet *packet=p->draft_initial?p->initial_packet:p->draft_packet;
        if(p->draft_initial && p->initial_confidence==0 && lie_draft_chain_state(p->draft_chain)==LIE_DRAFT_PICKS) {
            const lie_draft_chain_pick_row *pick_rows;uint32_t n;TRY(lie_draft_chain_pick_rows(p->draft_chain,&pick_rows,&n,e));
            if(n!=1 || pick_rows[0].logit_row)return fail(e,LIE_INVALID,"Serial initial sampling requires one head row");
            if(p->draft_map) {
                TRY(lie_cuda_mapped_sample_begin(p->initial_sample,p->mtp.b.tensors[LIE_QWB_LOGITS],lie_qcol_slice(p->mtp.flags[0],0,4),pick_rows[0].slot,pick_rows[0].position,e));
                p->initial_sample_pending=1;
            }
            else {
                const int32_t starts[2]={0,1};uint32_t slot=pick_rows[0].slot;uint64_t position=pick_rows[0].position;
                lie_cuda_sampling_streams_args args={1,sizeof(args),1,1,1,p->mtp.b.tensors[LIE_QWB_LOGITS],lie_qcol_slice(p->mtp.flags[0],0,4),starts,&slot,&position};
                TRY(lie_cuda_sampling_streams_begin(p->sampler,&args,&p->initial_unmapped_ticket,e));
                p->initial_sample_pending=2;
            }
            p->phase=LIE_QCOL_DRAFT_DEVICE;return LIE_OK;
        }
        if(packet && lie_draft_chain_state(p->draft_chain)==LIE_DRAFT_PICKS) {
            const lie_draft_chain_pick_row *pick_rows;uint32_t n;
            TRY(lie_draft_chain_pick_rows(p->draft_chain,&pick_rows,&n,e));
            uint32_t selected[LIE_QCOL_SLOTS],slots[LIE_QCOL_SLOTS];uint64_t positions[LIE_QCOL_SLOTS];
            for(uint32_t i=0;i<n;++i) {selected[i]=pick_rows[i].logit_row;slots[i]=pick_rows[i].slot;positions[i]=pick_rows[i].position;}
            TRY(lie_cuda_draft_packet_submit(packet,p->mtp.b.tensors[LIE_QWB_LOGITS],p->mtp.count,
                selected,slots,positions,n,lie_qcol_slice(p->mtp.flags[0],0,4),e));p->draft_packet_pending=n;
        } else TRY(result(cudaMemcpyAsync(p->pinned.data,p->mtp.flags[0].data,4,cudaMemcpyDeviceToHost,p->stream),e));
        TRY(lie_cuda_completion_arm(p->completion,&p->completion_ticket,e));p->phase=LIE_QCOL_DRAFT_DEVICE;return LIE_OK;
    }
    if(p->phase==LIE_QCOL_DRAFT_DEVICE) {
        if(p->initial_sample_pending) {
            uint32_t done;
            if(p->initial_sample_pending==1)TRY(lie_cuda_mapped_sample_observe(p->initial_sample,&done,e));
            else TRY(lie_cuda_sampling_streams_observe(p->sampler,p->initial_unmapped_ticket,&done,e));
            if(!done)return LIE_OK;
            lie_draft_pick pick={.probability=1}; /* Confidence0 does not use a probability. */
            if(p->initial_sample_pending==1)TRY(lie_cuda_mapped_sample_take(p->initial_sample,&pick.token,e));
            else {TRY(lie_cuda_sampling_streams_take(p->sampler,p->initial_unmapped_ticket,&pick.token,1,e));p->initial_unmapped_ticket=(lie_cuda_sampling_streams_ticket){0};}
            p->initial_sample_pending=0;
            TRY(completed(p,e));return lie_cuda_qwen_collective_draft_picked(p,&pick,1,e);
        }
        uint32_t done;TRY(lie_cuda_completion_observe(p->completion,p->completion_ticket,&done,e));if(!done)return LIE_OK;
        TRY(lie_cuda_completion_retire(p->completion,p->completion_ticket,e));p->completion_ticket=(lie_cuda_completion_ticket){0};
        lie_draft_pick picks[LIE_QCOL_SLOTS];uint32_t n=p->draft_packet_pending;
        if(n)TRY(lie_cuda_draft_packet_sample_retired(p->draft_initial?p->initial_packet:p->draft_packet,picks,n,e));
        else if(*(uint32_t*)p->pinned.data)return fail(e,LIE_BACKEND_FAILED,"Draft numerical validation failed");
        TRY(lie_qcol_retire(p,&p->mtp_ints,e));TRY(lie_qcol_retire(p,&p->mtp_ptrs,e));TRY(lie_qcol_retire(p,&p->mtp_caps,e));
        TRY(completed(p,e));p->draft_packet_pending=0;
        if(n)return lie_cuda_qwen_collective_draft_picked(p,picks,n,e);
        return LIE_OK;
    }
    return fail(e,LIE_INVALID,"No draft stage is runnable");
}
lie_status lie_cuda_qwen_collective_draft_get(lie_cuda_qwen_collective *p,lie_cuda_qwen_collective_draft_view *out,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(!out || p->phase!=LIE_QCOL_DRAFT_PICKS)return fail(e,LIE_INVALID,"Draft candidate cohort is not ready");
    const lie_draft_chain_pick_row *rows;uint32_t count;TRY(lie_draft_chain_pick_rows(p->draft_chain,&rows,&count,e));
    const lie_cuda_qwen_draft_weights *head=lie_cuda_qwen_weights_draft(p->weights);if(!head)return fail(e,LIE_INVALID,"Draft head is unavailable");
    uint32_t vocab=head->head.layout.rows;lie_cuda_span logits=lie_qcol_slice(p->mtp.b.tensors[LIE_QWB_LOGITS],0,(uint64_t)p->mtp.count*vocab*2);
    if(!logits.data)return fail(e,LIE_INVALID,"Draft head logits exceed their admitted buffer");
    *out=(lie_cuda_qwen_collective_draft_view){count,vocab,rows,logits};return LIE_OK;
}
lie_status lie_cuda_qwen_collective_draft_picked(lie_cuda_qwen_collective *p,const lie_draft_pick *picks,uint32_t n,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(p->phase!=LIE_QCOL_DRAFT_PICKS)return fail(e,LIE_INVALID,"No draft candidate cohort is awaiting picks");
    TRY(lie_draft_chain_picked(p->draft_chain,picks,n,e));
    if(lie_draft_chain_state(p->draft_chain)==LIE_DRAFT_DONE) {p->phase=LIE_QCOL_IDLE;p->draft_active=0;p->draft_valid=1;}
    else {p->mtp.staged=0;p->phase=LIE_QCOL_DRAFT_STAGE;}
    return LIE_OK;
}
lie_status lie_cuda_qwen_collective_draft_results(lie_cuda_qwen_collective *p,const lie_draft_chain_result **out,uint32_t *count,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(p->phase!=LIE_QCOL_IDLE || !p->draft_valid)return fail(e,LIE_INVALID,"Draft proposals are not complete");
    return lie_draft_chain_results(p->draft_chain,out,count,e);
}
