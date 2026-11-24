/* SPDX-License-Identifier: MIT */
/* Synthetic dispatch/capture faults, not neural inference or model sampling. */
#define lie_sequences_sampling_observed fixture_unsupported_sampling_scope
#include "fake_executor.c"
#undef lie_sequences_sampling_observed
#include "core_sampling_observer.h"

enum scope_mode { SUPPORTED, UNSUPPORTED, POST_FAILURE, REPEATED, MISSED, UNKNOWN_ROW };
static enum scope_mode mode;
static unsigned operations;
static unsigned events[5], identities[5];
static uint64_t delivered;

lie_status lie_sequences_sampling_observed(lie_sequence *const *rows,size_t n,
    const lie_sampling_scope_observer *observer,lie_sampling_observed_operation operation,
    void *context,lie_sampling_scope_info *info,lie_error *e) {
    assert(rows && n && n<=2 && observer && operation && info);
    if(mode==UNSUPPORTED)return LIE_UNSUPPORTED;
    float logits[]={0,1};
    lie_sampling_observation decision={.abi_version=LIE_SAMPLING_OBSERVER_ABI,
        .struct_bytes=sizeof(decision),.kind=LIE_SAMPLING_OBSERVE_TARGET_DRAW,
        .token=1,.rng_before=17,.rng_after=19,.logits=logits,.logit_count=2};
    lie_sampling_scope_controls controls={.abi_version=LIE_SAMPLING_SCOPE_ABI,
        .struct_bytes=sizeof(controls)};
    for(size_t i=0;i<n;++i)observer->observe(observer->context,i,&decision,&controls);
    *info=(lie_sampling_scope_info){LIE_SAMPLING_SCOPE_ABI,sizeof(*info),n,0,0,(uint32_t)n};
    if(mode==MISSED || mode==UNKNOWN_ROW) {
        observer->missed(observer->context,mode==MISSED?0:SIZE_MAX,LIE_RESOURCE_LIMIT);
        info->missed_events=1;info->capture_failed=1;
    }
    ++operations;
    lie_status rc=operation(context,e);
    if(mode==REPEATED)assert(operation(context,e)==LIE_INVALID);
    if(mode==POST_FAILURE) {
        snprintf(e->message,sizeof(e->message),"synthetic capture failure after operation");
        return LIE_RESOURCE_LIMIT;
    }
    return rc;
}
static void observe(void *context,const lie_core_sampling_event *event) {
    assert(context==events);
    assert(event->abi_version==LIE_CORE_SAMPLING_OBSERVER_ABI &&
           event->struct_bytes==sizeof(*event));
    assert(event->kind>=LIE_CORE_SAMPLING_BEGIN && event->kind<=LIE_CORE_SAMPLING_END);
    ++events[event->kind];++delivered;
    if(event->job_id) {
        assert(event->job_id==101 || event->job_id==102);
        assert(event->position_before==4 && event->reserved_tokens>=1);
        if(event->job_id==101)assert(event->reasoning_before && !event->forced);
        if(event->job_id==102)assert(!event->reasoning_before && event->forced);
        ++identities[event->job_id-100];
    } else assert(event->kind==LIE_CORE_SAMPLING_MISSED && mode==UNKNOWN_ROW);
    if(event->kind==LIE_CORE_SAMPLING_DECISION) {
        assert(event->decision && event->controls);
        assert(event->decision->rng_before==17 && event->decision->rng_after==19);
        assert(event->decision->logits[1]==1);
    } else assert(!event->decision && !event->controls);
    if(event->kind==LIE_CORE_SAMPLING_END)assert(event->outcome);
    else assert(!event->outcome);
}
static lie_core_sampling_info snapshot(lie_core *w) {
    lie_core_sampling_info out={.abi_version=LIE_CORE_SAMPLING_OBSERVER_ABI,
                              .struct_bytes=sizeof(out)};
    assert(lie_core_sampling_observer_snapshot(w,&out,NULL)==LIE_OK);return out;
}
static lie_core_sampling_observer configuration(uint64_t cap) {
    return (lie_core_sampling_observer){LIE_CORE_SAMPLING_OBSERVER_ABI,
        sizeof(lie_core_sampling_observer),cap,observe,events};
}
static void configuration_checks(lie_core *w) {
    lie_error e={0};lie_core_sampling_observer cfg=configuration(20),invalid=cfg;
    lie_core_sampling_info before=snapshot(w),out=before;
    assert(!before.enabled && !before.revision);
    assert(lie_core_sampling_observer_configure(NULL,&cfg,&e)==LIE_INVALID);
    invalid.abi_version++;
    assert(lie_core_sampling_observer_configure(w,&invalid,&e)==LIE_INVALID);
    invalid=cfg;invalid.struct_bytes--;
    assert(lie_core_sampling_observer_configure(w,&invalid,&e)==LIE_INVALID);
    invalid=cfg;invalid.max_events=0;
    assert(lie_core_sampling_observer_configure(w,&invalid,&e)==LIE_INVALID);
    invalid.max_events=LIE_CORE_SAMPLING_MAX_EVENTS+1ull;
    assert(lie_core_sampling_observer_configure(w,&invalid,&e)==LIE_INVALID);
    invalid=cfg;invalid.observe=NULL;
    assert(lie_core_sampling_observer_configure(w,&invalid,&e)==LIE_INVALID);
    out.struct_bytes--;
    assert(lie_core_sampling_observer_snapshot(w,&out,&e)==LIE_INVALID);
    assert(out.struct_bytes==before.struct_bytes-1);
    w->preparing=1;assert(lie_core_sampling_observer_configure(w,&cfg,&e)==LIE_RESOURCE_LIMIT);
    w->preparing=0;w->dispatch=(lie_job *)w;
    assert(lie_core_sampling_observer_configure(w,NULL,&e)==LIE_RESOURCE_LIMIT);
    w->dispatch=NULL;w->jobs[3]=(lie_job *)w;
    assert(lie_core_sampling_observer_configure(w,&cfg,&e)==LIE_RESOURCE_LIMIT);
    w->jobs[3]=NULL;atomic_store(&w->stop,true);
    assert(lie_core_sampling_observer_configure(w,&cfg,&e)==LIE_CANCELLED);
    atomic_store(&w->stop,false);w->info.state=LIE_FAILED;
    assert(lie_core_sampling_observer_configure(w,&cfg,&e)==LIE_BACKEND_FAILED);
    w->info.state=LIE_READY;
    assert(lie_core_sampling_observer_configure(w,&cfg,&e)==LIE_OK);
    cfg.observe=NULL;assert(w->sampling_observer.observe==observe);
    assert(snapshot(w).revision==1 && snapshot(w).enabled);
    assert(lie_core_sampling_observer_configure(w,NULL,&e)==LIE_OK);
    assert(snapshot(w).revision==1 && !snapshot(w).enabled);
    w->sampling_observation.revision=UINT64_MAX;cfg=configuration(20);
    assert(lie_core_sampling_observer_configure(w,&cfg,&e)==LIE_RESOURCE_LIMIT);
    w->sampling_observation.revision=1;
}
static void exercise_dispatch(lie_core *w,enum scope_mode requested,unsigned width,
                     unsigned rows_count,uint64_t cap,bool cancelled,bool failed,
                     bool first_only,unsigned new_selected_rows) {
    mode=requested;operations=0;delivered=0;
    memset(events,0,sizeof(events));memset(identities,0,sizeof(identities));
    lie_error e={0};lie_core_sampling_observer cfg=configuration(cap);
    lie_status configured = first_only ? lie_core_sampling_observer_configure_initial(w,&cfg,&e)
                                       : lie_core_sampling_observer_configure(w,&cfg,&e);
    assert(configured==LIE_OK);
    lie_model *model=NULL;lie_model_options opts={LIE_EXECUTOR_ABI,sizeof(opts),128,4,LIE_ROPE_NATIVE};
    assert(lie_backend_open_mtp(":fixture:",&opts,2,":fixture:",3,&model,&e)==LIE_OK);
    lie_sequence *seq[3]={0};lie_flow *flow[3]={0};lie_job jobs[3]={0};
    lie_inference_row rows[3]={0};const size_t indices[]={4,6,1};bool forced[]={false,false,true};
    lie_flow_options fo={1,8,4096};int32_t tokens[]={1,10,10,10};
    for(unsigned i=0;i<3;++i) {
        assert(lie_sequence_create(model,&seq[i],&e)==LIE_OK);
        tokens[0]=failed && i==1?20:1;
        assert(lie_sequence_prefill(seq[i],tokens,4,&e)==LIE_OK);
        assert(lie_flow_create(&fo,&flow[i])==LIE_FLOW_OK);
        rows[i]=(lie_inference_row){.sequence=seq[i],.flow=flow[i],.position=4,
            .context=128,.vocab=2048,.step_tokens=width};
        jobs[i].trace_id=100+i;jobs[i].reasoning.active=i==1;
        /* Row 0 is always new and blocked. Bits 0 and 1 identify the
         * first and second selected row independently of their job slots. */
        if (i && !(new_selected_rows & (1u << (i-1)))) jobs[i].info.output_tokens=1;
        snprintf(jobs[i].output_identity,sizeof(jobs[i].output_identity),"fixture-%u",i);
        w->jobs[indices[i]]=&jobs[i];
        if(i && i<=rows_count)assert(lie_flow_request(flow[i],width)==LIE_FLOW_OK);
    }
    lie_inference_batch batch;
    assert(lie_inference_prepare(rows,3,2,&batch,&e)==LIE_OK && batch.selected==rows_count);
    assert(rows[0].blocked && !rows[0].selected && rows[1].selected);
    assert(lie_core_sampling_observer_configure(w,NULL,&e)==LIE_RESOURCE_LIMIT);
    if(cancelled)lie_sequence_cancel(seq[1]);
    fake_calls_reset();e=(lie_error){0};
    lie_status rc=lie_core_run_sampling_observed(w,rows,indices,3,&batch,forced,&e);
    assert(rc==(failed?LIE_BACKEND_FAILED:LIE_OK));
    bool observed = !first_only || new_selected_rows != 0;
    assert(operations==(unsigned)(observed && requested!=UNSUPPORTED));
    assert(fake_calls_snapshot().decode==width*rows_count);
    if(failed)assert(strstr(e.message,"invalid_decode_frontier")==e.message);
    else {
        assert(!e.message[0]);
        assert(rows[1].burst.status==(cancelled?LIE_CANCELLED:LIE_OK));
        if(!cancelled)assert(rows[1].burst.emitted==width && rows[1].burst.position==4+width);
        if(rows_count==2)assert(rows[2].burst.emitted==width && rows[2].burst.position==4+width);
    }
    lie_core_sampling_info info=snapshot(w);
    assert(info.scopes==(unsigned)observed && info.delivered_events==delivered);
    if (!observed) assert(!delivered && !info.missed_events);
    bool incomplete=observed && (requested!=SUPPORTED || cap<3*rows_count);
    assert(info.incomplete_scopes==(uint64_t)incomplete && info.capture_failed==incomplete);
    if(observed && cap>=3*rows_count+1) {
        assert(events[LIE_CORE_SAMPLING_BEGIN]==rows_count && events[LIE_CORE_SAMPLING_END]==rows_count);
        assert(events[LIE_CORE_SAMPLING_DECISION]==(requested==UNSUPPORTED?0:rows_count));
        assert(events[LIE_CORE_SAMPLING_MISSED]==(requested==MISSED || requested==UNKNOWN_ROW));
    }
    if(observed) assert(info.last_operation_status==rc);
    if(requested==UNSUPPORTED)assert(info.last_scope_status==LIE_UNSUPPORTED);
    if(requested==POST_FAILURE)assert(info.last_scope_status==LIE_RESOURCE_LIMIT);
    for(unsigned i=0;i<3;++i) {
        if(rows[i].reserved)assert(lie_flow_abort(flow[i],rows[i].reservation.ticket,1)==LIE_FLOW_OK);
        assert(lie_sequence_close(&seq[i],&e)==LIE_OK);
        assert(lie_flow_cancel(flow[i])==LIE_FLOW_OK);
        assert(lie_flow_destroy(&flow[i])==LIE_FLOW_OK);w->jobs[indices[i]]=NULL;
    }
    assert(lie_model_close(&model,&e)==LIE_OK);
    assert(lie_core_sampling_observer_configure(w,NULL,&e)==LIE_OK);
    lie_core_sampling_info disabled=snapshot(w);
    assert(!disabled.enabled && disabled.revision==info.revision &&
           disabled.delivered_events==info.delivered_events &&
           disabled.missed_events==info.missed_events && disabled.scopes==info.scopes &&
           disabled.incomplete_scopes==info.incomplete_scopes);
}
static void exercise(lie_core *w,enum scope_mode requested,unsigned width,
                     unsigned rows_count,uint64_t cap,bool cancelled,bool failed) {
    exercise_dispatch(w,requested,width,rows_count,cap,cancelled,failed,false,0);
}
int main(void) {
    lie_core *w=calloc(1,sizeof(*w));assert(w);
    assert(!pthread_mutex_init(&w->gate,NULL));atomic_init(&w->stop,false);
    configuration_checks(w);fake_decode_delay_ns(0);
    for(enum scope_mode m=SUPPORTED;m<=UNKNOWN_ROW;++m) {
        exercise(w,m,1,1,100,false,false);
        exercise(w,m,1,2,100,false,false);
        exercise(w,m,3,2,100,false,false);
    }
    exercise(w,SUPPORTED,1,2,100,true,false);
    exercise(w,SUPPORTED,1,1,100,false,true);
    exercise(w,POST_FAILURE,1,1,100,false,true);
    for(uint64_t cap=1;cap<6;++cap)exercise(w,SUPPORTED,1,2,cap,false,false);
    /* A source budget above the old 4M ceiling is accepted by the actual core
     * and preserves exactly-once dispatch and ordinary fixture output. */
    exercise(w,SUPPORTED,1,2,4u*1024u*1024u+493331u,false,false);
    for(unsigned new_rows=0;new_rows<4;++new_rows)
        exercise_dispatch(w,SUPPORTED,3,2,100,false,false,true,new_rows);
    exercise_dispatch(w,SUPPORTED,1,1,100,false,true,true,0);
    assert(!pthread_mutex_destroy(&w->gate));free(w);
    puts("Core passive observation, mapping, caps, refusal, cancellation and exactly-once dispatch: PASS (NOT-INFERENCE)");
}
