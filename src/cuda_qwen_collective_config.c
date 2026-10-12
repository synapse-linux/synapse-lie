/* SPDX-License-Identifier: MIT */
/* Per-Stream sampling configuration, retaining TensorFold17c73e18 numerical
 * rules. Only private sampling resources are re-admitted between retired
 * rounds; the shared model/State/buffers/pending/cache gate are preserved. */
#include "cuda_qwen_collective_internal.h"
#include <stdio.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
static int equal(lie_draft_sampling a,lie_draft_sampling b) {
    return a.present==b.present && (!a.present || (a.options.seed==b.options.seed &&
        a.options.temperature==b.options.temperature && a.options.top_k==b.options.top_k &&
        a.options.top_p==b.options.top_p && a.min_p==b.min_p));
}
static void subtract(lie_cuda_qwen_collective *p,uint64_t device,uint64_t pinned,uint64_t metadata) {
    p->sizes.device_bytes-=device;p->sizes.pinned_bytes-=pinned;p->sizes.metadata_bytes-=metadata;
}
static void add(lie_cuda_qwen_collective *p,uint64_t device,uint64_t pinned,uint64_t metadata) {
    p->sizes.device_bytes+=device;p->sizes.pinned_bytes+=pinned;p->sizes.metadata_bytes+=metadata;
}
static lie_cuda_draft_packet_options packet_options(lie_cuda_qwen_collective *p,const lie_draft_sampling *sampling,uint32_t columns) {
    lie_cuda_draft_packet_options o={.abi_version=1,.struct_bytes=sizeof(o),
        .sampler={1,sizeof(lie_draft_sampler_options),columns,p->c->vocab,p->options.slots,sampling,p->draft_map,
            (size_t)(p->options.metadata_budget_bytes-p->sizes.metadata_bytes)},
        .device_budget_bytes=p->options.device_budget_bytes-p->sizes.device_bytes,
        .pinned_budget_bytes=p->options.pinned_budget_bytes-p->sizes.pinned_bytes,
        .metadata_budget_bytes=p->options.metadata_budget_bytes-p->sizes.metadata_bytes};
    return o;
}
lie_status lie_cuda_qwen_collective_sampling_configure(lie_cuda_qwen_collective *p,const lie_draft_sampling *sampling,uint32_t n,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));TRY(lie_qcol_prefix_check(p,e));
    if(p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p) || !p->sampler || !sampling || n!=p->options.slots ||
       (uintptr_t)sampling%_Alignof(lie_draft_sampling) || (uint64_t)n*sizeof(*sampling)>UINTPTR_MAX-(uintptr_t)sampling ||
       p->draft_active || p->draft_packet_pending || p->initial_sample_pending || p->completion_ticket.owner || p->gdn_completion_ticket.owner ||
       p->resume_snapshot)return fail(e,LIE_INVALID,"Sampling configuration requires retired original producers");
    lie_draft_sampling copied[LIE_QCOL_SLOTS];memcpy(copied,sampling,(size_t)n*sizeof(*copied));
    uint32_t changed=0;
    for(uint32_t i=0;i<n;++i)if(!equal(copied[i],p->main_sampling[i]) || (p->draft_packet && !equal(copied[i],p->draft_sampling[i]))) {
        lie_qwen_request_slot_status s;TRY(lie_qwen_request_policy_slot(p->policy,i,&s,e));
        if(s.phase==LIE_QWEN_REQUEST_SLOT_FILLING || s.phase==LIE_QWEN_REQUEST_SLOT_LIVE)
            return fail(e,LIE_INVALID,"Cannot change an active Stream sampling profile");
        changed=1;
    }
    if(!changed)return LIE_OK;
    /* Pure profile validation before any old allocation is relinquished. */
    int32_t starts[LIE_QCOL_SLOTS+1];for(uint32_t i=0;i<=n;++i)starts[i]=(int32_t)i;
    lie_sampling_groups_args args={1,sizeof(args),n,n,p->c->vocab,starts,copied};lie_sampling_groups groups;
    TRY(lie_sampling_groups_plan(&args,&groups,e));
    const lie_cuda_qwen_draft_weights *head=lie_cuda_qwen_weights_draft(p->weights);
    uint32_t grouped=p->draft_packet!=NULL,initial=p->initial_packet!=NULL;
    if((grouped && (!head || ((p->draft_map!=NULL)!=(head->ids.data!=NULL)))) ||
       (initial && (!grouped || (p->draft_map && !p->initial_sample))))
        return fail(e,LIE_INVALID,"Original sampling producer family is incomplete");
    if(grouped) {
        lie_cuda_draft_packet_options o=packet_options(p,copied,head->head.layout.rows);size_t bytes;
        o.sampler.metadata_budget_bytes=SIZE_MAX;
        TRY(lie_draft_sampler_plan(&o.sampler,&bytes,e));
        if(initial)TRY(lie_draft_initial_sampler_plan(&o.sampler,&bytes,e));
    }
    lie_cuda_sampling_streams_status state;TRY(lie_cuda_sampling_streams_snapshot(p->sampler,&state,e));
    if(state.phase!=LIE_SAMPLE_STREAMS_IDLE || state.needs_drain)return fail(e,LIE_INVALID,"Main producer still owns numerical loans");
    lie_cuda_completion_state bridge;TRY(lie_cuda_completion_snapshot(p->completion,&bridge,e));
    if(bridge.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Sampling configuration requires the idle shared completion");
    lie_cuda_sampling_streams_sizes main;lie_cuda_draft_packet_sizes chain={0},first={0};lie_cuda_mapped_sample_sizes mapped={0};
    TRY(lie_cuda_sampling_streams_sizes_get(p->sampler,&main,e));
    if(grouped)TRY(lie_cuda_draft_packet_snapshot(p->draft_packet,&chain,e));
    if(initial) {
        TRY(lie_cuda_draft_packet_snapshot(p->initial_packet,&first,e));
        if(p->initial_sample)TRY(lie_cuda_mapped_sample_sizes_get(p->initial_sample,&mapped,e));
    }
    /* From the first retirement onward, failure poisons this owner. Each
     * partially retained old/new producer remains attached for checked close.
     * No second set of live sampling arenas is admitted speculatively. */
    p->phase=LIE_QCOL_FAILED;
    if(initial) {
        if(p->initial_sample){TRY(lie_cuda_mapped_sample_close(&p->initial_sample,e));subtract(p,mapped.device_bytes,mapped.pinned_bytes,mapped.metadata_bytes);}
        TRY(lie_cuda_draft_packet_close_retired(&p->initial_packet,e));subtract(p,first.device_bytes,first.pinned_bytes,first.metadata_bytes);
    }
    if(grouped){TRY(lie_cuda_draft_packet_close_retired(&p->draft_packet,e));subtract(p,chain.device_bytes,chain.pinned_bytes,chain.metadata_bytes);}
    TRY(lie_cuda_sampling_streams_close(&p->sampler,e));subtract(p,main.device_bytes,main.pinned_bytes,main.metadata_bytes);
    lie_cuda_sampling_streams_options o={1,sizeof(o),n,p->options.depth+1,p->sizes.slots.buffers.roles[LIE_QWB_DECODE].options.rows,p->c->vocab,copied,
        p->options.device_budget_bytes-p->sizes.device_bytes,p->options.pinned_budget_bytes-p->sizes.pinned_bytes,p->options.metadata_budget_bytes-p->sizes.metadata_bytes};
    TRY(lie_cuda_sampling_streams_create(p->memory,p->completion,&o,&p->sampler,e));
    TRY(lie_cuda_sampling_streams_sizes_get(p->sampler,&main,e));add(p,main.device_bytes,main.pinned_bytes,main.metadata_bytes);
    if(grouped) {
        lie_cuda_draft_packet_options d=packet_options(p,copied,head->head.layout.rows);
        TRY(lie_cuda_draft_packet_create(p->memory,&d,&p->draft_packet,e));
        TRY(lie_cuda_draft_packet_snapshot(p->draft_packet,&chain,e));add(p,chain.device_bytes,chain.pinned_bytes,chain.metadata_bytes);
        if(initial) {
            d=packet_options(p,copied,head->head.layout.rows);TRY(lie_cuda_draft_initial_packet_create(p->memory,&d,&p->initial_packet,e));
            TRY(lie_cuda_draft_packet_snapshot(p->initial_packet,&first,e));add(p,first.device_bytes,first.pinned_bytes,first.metadata_bytes);
            if(p->draft_map) {
                lie_cuda_mapped_sample_options m={1,sizeof(m),head->head.layout.rows,p->c->vocab,n,copied,head->ids,
                    p->options.device_budget_bytes-p->sizes.device_bytes,p->options.pinned_budget_bytes-p->sizes.pinned_bytes,p->options.metadata_budget_bytes-p->sizes.metadata_bytes};
                TRY(lie_cuda_mapped_sample_create(p->memory,p->completion,&m,&p->initial_sample,e));
                TRY(lie_cuda_mapped_sample_sizes_get(p->initial_sample,&mapped,e));add(p,mapped.device_bytes,mapped.pinned_bytes,mapped.metadata_bytes);
            }
        }
        memcpy(p->draft_sampling,copied,(size_t)n*sizeof(*copied));
    }
    memcpy(p->main_sampling,copied,(size_t)n*sizeof(*copied));
    p->sampling_ticket=(lie_cuda_sampling_streams_ticket){0};
    p->initial_unmapped_ticket=(lie_cuda_sampling_streams_ticket){0};
    p->draft_valid=p->verify_valid=p->sample_valid=p->sample_count=p->sample_joined=p->initial_mask=0;
    p->phase=LIE_QCOL_IDLE;return LIE_OK;
}
