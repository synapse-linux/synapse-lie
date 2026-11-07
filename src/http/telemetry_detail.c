/* SPDX-License-Identifier: MIT */
#include "prompt_budget_wire.h"
#include "telemetry_detail.h"
#include "telemetry_state.h"
#include <stdio.h>

static void publish_preparation(lie_http_telemetry_view *s,
                                const lie_preparation_info *info, bool force) {
    lie_http_telemetry_state *state = s->telemetry;
    (void)lie_gauge_set(s->metrics,state->preparation_available,info->available);
    (void)lie_gauge_set(s->metrics,state->preparation_valid,
                        info->available&&info->timing_valid);
    (void)lie_gauge_set(s->metrics,state->preparation_io,info->io_outstanding);
    (void)lie_gauge_set(s->metrics,state->preparation_tickets,info->tickets);
    const lie_preparation_info *old=&state->preparation_seen;
    uint64_t bytes[]={info->prepared_bytes,info->consumed_bytes,
                      info->discarded_bytes,info->read_bytes};
    uint64_t seen[]={old->prepared_bytes,old->consumed_bytes,
                     old->discarded_bytes,old->read_bytes};
    uint64_t memory[]={info->owned_bytes,info->staged_bytes,
                       info->reader_owned_bytes,info->reader_output_bytes};
    for(unsigned k=0;k<4;++k){
        if(bytes[k]>seen[k])
            (void)lie_counter_add(s->metrics,state->preparation_bytes[k],
                                  (double)(bytes[k]-seen[k]));
        (void)lie_gauge_set(s->metrics,state->preparation_memory[k],
                            (double)memory[k]);
    }
    if(info->observed_wait_ns>old->observed_wait_ns)
        (void)lie_counter_add(s->metrics,state->preparation_wait,
            (double)(info->observed_wait_ns-old->observed_wait_ns)/1e9);
    uint64_t now=(state->debug_timings||state->debug_pipeline)?lie_monotonic_ns():0;
    if(info->available&&(state->debug_timings||state->debug_pipeline)&&
       (info->submitted!=old->submitted||info->io_outstanding!=old->io_outstanding||force)&&
       (force||!state->preparation_last_ns||now-state->preparation_last_ns>=UINT64_C(1000000000))){
        printf("LIE preparation: reads pending %u | tickets %u | prepared %llu B | consumed %llu B | discarded %llu B | observed read wait sum %.6f s | plan/stage/reader memory %llu/%llu/%llu B | %s; wait includes owner delay and may overlap compute\n",
            info->io_outstanding,info->tickets,(unsigned long long)info->prepared_bytes,
            (unsigned long long)info->consumed_bytes,(unsigned long long)info->discarded_bytes,
            (double)info->observed_wait_ns/1e9,(unsigned long long)info->owned_bytes,
            (unsigned long long)info->staged_bytes,(unsigned long long)info->reader_owned_bytes,
            info->timing_valid?"valid":"invalid counters");
        state->preparation_last_ns=now;fflush(stdout);
    }
    state->preparation_seen=*info;
}
static json_object *preparation_json(const lie_preparation_info *info) {
    json_object *j=json_object_new_object();
    json_object_object_add(j,"available",json_object_new_boolean(info->available));
    json_object_object_add(j,"timing_valid",json_object_new_boolean(info->available&&info->timing_valid));
    json_object_object_add(j,"wait_scope",json_object_new_string("sum_submit_to_completion_observed; includes_owner_delay; overlaps_compute"));
    json_object_object_add(j,"memory_scope",json_object_new_string("plan+stage+reader allocations; reader_output borrows stage; excludes stacks and allocator/driver overhead"));
#define PREPARATION_FIELD(name) json_object_object_add(j,#name,json_object_new_uint64(info->name))
    PREPARATION_FIELD(tickets);PREPARATION_FIELD(io_outstanding);PREPARATION_FIELD(owned_bytes);
    PREPARATION_FIELD(peak_owned_bytes);PREPARATION_FIELD(staged_bytes);PREPARATION_FIELD(peak_staged_bytes);
    PREPARATION_FIELD(reader_owned_bytes);PREPARATION_FIELD(reader_output_bytes);
    PREPARATION_FIELD(submitted);PREPARATION_FIELD(bound);PREPARATION_FIELD(consumed);PREPARATION_FIELD(discarded);
    PREPARATION_FIELD(io_failures);PREPARATION_FIELD(prepared_bytes);PREPARATION_FIELD(consumed_bytes);
    PREPARATION_FIELD(discarded_bytes);PREPARATION_FIELD(observed_wait_ns);
    PREPARATION_FIELD(read_calls);PREPARATION_FIELD(read_bytes);PREPARATION_FIELD(cache_hits);
#undef PREPARATION_FIELD
    return j;
}
static json_object *phase_throughput_json(const lie_phase_throughput *p){
    json_object *j=json_object_new_object();
#define PHASE_FIELD(name) json_object_object_add(j,#name,json_object_new_uint64(p->name))
    PHASE_FIELD(calls);PHASE_FIELD(tokens);PHASE_FIELD(duration_ns);PHASE_FIELD(failed_calls);
    PHASE_FIELD(chunk_calls);PHASE_FIELD(chunk_tokens);PHASE_FIELD(chunk_ns);
    PHASE_FIELD(active);
#undef PHASE_FIELD
    json_object_object_add(j,"valid",json_object_new_boolean(p->valid));
    json_object_object_add(j,"scope",json_object_new_string(
        p->scope==LIE_TIMING_PREPARED_PHASES?"prepared_phase_union":"completed_executor_calls"));
    double rate;
    json_object_object_add(j,"instant_tokens_per_second",lie_throughput_rate(p,true,&rate)?json_object_new_double(rate):NULL);
    json_object_object_add(j,"mean_tokens_per_second",lie_throughput_rate(p,false,&rate)?json_object_new_double(rate):NULL);
    return j;
}
json_object *lie_http_throughput_json(const lie_throughput_info *info){
    json_object *j=json_object_new_object();
    json_object_object_add(j,"scope",json_object_new_string(
        info->prefill.scope==LIE_TIMING_PREPARED_PHASES?"per_phase":"completed_executor_calls"));
    json_object_object_add(j,"mean_scope",json_object_new_string("core_lifetime"));
    json_object_object_add(j,"instant_scope",json_object_new_string("current_one_second_service_chunk"));
    json_object_object_add(j,"prefill",phase_throughput_json(&info->prefill));
    json_object_object_add(j,"decode",phase_throughput_json(&info->decode));
    json_object_object_add(j,"cached_tokens",json_object_new_uint64(info->cached_tokens));
    json_object_object_add(j,"cache_count_valid",json_object_new_boolean(info->cache_count_valid));
    return j;
}
static const char *completion_finish(lie_job_finish f){
    const char *names[]={"none","stop","length","cancel","invalid","backend"};
    return f>=LIE_FINISH_NONE&&f<=LIE_FINISH_BACKEND?names[f]:"unknown";
}
static void completion_counts(const lie_completion_info *i,uint64_t v[6]){
    v[0]=i->empty_open;v[1]=i->empty_closed;v[2]=i->empty_no_reasoning;
    v[3]=i->stop_token_known;v[4]=i->stop_token_unknown;v[5]=i->whitespace_only;
}
static void publish_completions(lie_http_telemetry_view *s,const lie_completion_info *i){
    uint64_t v[6],old[6];completion_counts(i,v);completion_counts(&s->telemetry->completions_seen,old);
    for(unsigned k=0;k<6;++k)if(v[k]>old[k])
        (void)lie_counter_add(s->metrics,s->telemetry->completion_counters[k],(double)(v[k]-old[k]));
    if(s->telemetry->debug_completions&&i->retired_jobs!=s->telemetry->completions_seen.retired_jobs){
        const lie_job_completion_info *r=&i->last;char token[32]="unavailable";
        if(r->terminal_token>=0)snprintf(token,sizeof(token),"%d",r->terminal_token);
        printf("LIE completion: job %llu | finish %s | output %u | reasoning %u (%s) | close marker %s | pending close bytes %u | answer %s | stop string %s | terminal token %s | retired total %llu; latest snapshot\n",
            (unsigned long long)r->job_id,completion_finish(r->finish),r->output_tokens,r->reasoning_tokens,
            r->reasoning_open?"open":r->thinking?"closed":"disabled",r->close_seen?"seen":"not seen",
            r->pending_close_bytes,r->answer_whitespace_only?"whitespace-only":r->has_answer?"present":"empty",
            r->stop_string?"matched":"none",token,
            (unsigned long long)i->retired_jobs);fflush(stdout);
    }
    s->telemetry->completions_seen=*i;
}
static json_object *completions_json(const lie_completion_info *i){
    json_object *j=json_object_new_object();uint64_t values[6];completion_counts(i,values);
    json_object_object_add(j,"retired_jobs",json_object_new_uint64(i->retired_jobs));
    for(unsigned k=0;k<6;++k)json_object_object_add(j,lie_http_completion_kinds[k],json_object_new_uint64(values[k]));
    json_object *last=NULL;
    if(i->last.retired){
        const lie_job_completion_info *r=&i->last;last=json_object_new_object();
        json_object_object_add(last,"finish",json_object_new_string(completion_finish(r->finish)));
#define COMPLETE_UINT(name) json_object_object_add(last,#name,json_object_new_uint64(r->name))
        COMPLETE_UINT(job_id);COMPLETE_UINT(output_tokens);COMPLETE_UINT(reasoning_tokens);COMPLETE_UINT(pending_close_bytes);
#undef COMPLETE_UINT
#define COMPLETE_BOOL(name) json_object_object_add(last,#name,json_object_new_boolean(r->name))
        COMPLETE_BOOL(thinking);COMPLETE_BOOL(reasoning_open);COMPLETE_BOOL(close_seen);COMPLETE_BOOL(has_answer);COMPLETE_BOOL(stop_string);
        COMPLETE_BOOL(answer_whitespace_only);
#undef COMPLETE_BOOL
        json_object_object_add(last,"terminal_token",r->terminal_token>=0?json_object_new_int(r->terminal_token):NULL);
    }
    json_object_object_add(j,"last",last);return j;
}
static const char *loop_mode_name(lie_loop_mode mode){
    return mode==LIE_LOOP_OFF?"off":mode==LIE_LOOP_STOP?"stop":"report";
}
static void loop_values(const lie_loop_info *i,uint64_t v[6]){
    v[0]=i->observed_tokens;v[1]=i->detected_jobs;v[2]=i->episodes;
    v[3]=i->stopped_jobs;v[4]=i->reasoning_episodes;v[5]=i->answer_episodes;
}
static void publish_loops(lie_http_telemetry_view *s,const lie_loop_info *i){
    uint64_t v[6],old[6];loop_values(i,v);loop_values(&s->telemetry->loops_seen,old);
    for(unsigned k=0;k<6;++k)if(v[k]>old[k])
        (void)lie_counter_add(s->metrics,s->telemetry->loop_counters[k],(double)(v[k]-old[k]));
    uint64_t last[]={i->last.period_tokens,i->last.repetitions,i->last.end_offset-i->last.start_offset};
    for(unsigned k=0;k<3;++k){
        if(i->episodes)(void)lie_gauge_set(s->metrics,s->telemetry->loop_last[k],(double)last[k]);
        else (void)lie_gauge_unset(s->metrics,s->telemetry->loop_last[k]);
    }
    if(s->telemetry->debug_loops&&(i->episodes!=s->telemetry->loops_seen.episodes||i->stopped_jobs!=s->telemetry->loops_seen.stopped_jobs)){
        printf("LIE token loop: job %llu | %s | period %u tokens | repetitions %u | span %llu tokens | output offsets %llu..%llu | detected at %llu | action %s | total episodes %llu; exact repetition, not a correctness verdict\n",
            (unsigned long long)i->last_job_id,i->last.reasoning?"reasoning":"answer",
            i->last.period_tokens,i->last.repetitions,(unsigned long long)last[2],
            (unsigned long long)i->last.start_offset,(unsigned long long)i->last.end_offset,
            (unsigned long long)i->last.detected_at,i->last.stopped?"cancelled":loop_mode_name(i->last_mode),
            (unsigned long long)i->episodes);
        fflush(stdout);
    }
    s->telemetry->loops_seen=*i;
}
static json_object *loops_json(const lie_loop_info *i){
    json_object *j=json_object_new_object(),*policy=json_object_new_object(),*last=NULL;
    json_object_object_add(j,"scope",json_object_new_string("exact consecutive accepted output token IDs; suspected repetition, not a correctness verdict"));
    json_object_object_add(policy,"mode",json_object_new_string(loop_mode_name(i->policy.mode)));
    json_object_object_add(policy,"max_period",json_object_new_int64(i->policy.max_period));
    json_object_object_add(policy,"min_repetitions",json_object_new_int64(i->policy.min_repetitions));
    json_object_object_add(policy,"min_tokens",json_object_new_int64(i->policy.min_tokens));
    json_object_object_add(j,"policy",policy);
#define LOOP_FIELD(name) json_object_object_add(j,#name,json_object_new_uint64(i->name))
    LOOP_FIELD(observed_tokens);LOOP_FIELD(detected_jobs);LOOP_FIELD(episodes);
    LOOP_FIELD(stopped_jobs);LOOP_FIELD(reasoning_episodes);LOOP_FIELD(answer_episodes);
#undef LOOP_FIELD
    if(i->episodes){
        last=json_object_new_object();
        json_object_object_add(last,"job_id",json_object_new_uint64(i->last_job_id));
        json_object_object_add(last,"mode",json_object_new_string(loop_mode_name(i->last_mode)));
        json_object_object_add(last,"phase",json_object_new_string(i->last.reasoning?"reasoning":"answer"));
#define LOOP_LAST(name) json_object_object_add(last,#name,json_object_new_uint64(i->last.name))
        LOOP_LAST(start_offset);LOOP_LAST(detected_at);LOOP_LAST(end_offset);
        LOOP_LAST(period_tokens);LOOP_LAST(repetitions);
#undef LOOP_LAST
        json_object_object_add(last,"active_suffix",json_object_new_boolean(i->last.active));
        json_object_object_add(last,"stopped",json_object_new_boolean(i->last.stopped));
    }
    json_object_object_add(j,"last",last);return j;
}
static void diagnostic_times(const lie_diagnostics_info *d,uint64_t values[8]){
    values[0]=d->owner_other_ns;values[1]=d->poll_active_ns;values[2]=d->poll_idle_ns;
    values[3]=d->decode_gap_ns;values[4]=d->gap_other_service_ns;values[5]=d->blocked_ns;
    values[6]=d->restore.duration_ns;values[7]=d->capture.duration_ns;
}
static void diagnostic_host_cpu_times(const lie_diagnostics_info *d,uint64_t values[6]){
    values[0]=d->owner_cpu_ns;values[1]=d->owner_snapshot_cpu_ns;
    values[2]=d->owner_prepare_cpu_ns;values[3]=d->owner_steering_cpu_ns;
    values[4]=d->owner_slot_scan_cpu_ns;values[5]=d->owner_store_cpu_ns;
}
static void publish_diagnostics(lie_http_telemetry_view *s,const lie_diagnostics_info *d,bool force){
    uint64_t values[8],seen[8];diagnostic_times(d,values);diagnostic_times(&s->telemetry->diagnostics_seen,seen);
    uint64_t cpu[6],cpu_seen[6];diagnostic_host_cpu_times(d,cpu);
    diagnostic_host_cpu_times(&s->telemetry->diagnostics_seen,cpu_seen);
    (void)lie_gauge_set(s->metrics,s->telemetry->diagnostic_enabled,d->enabled?1:0);
    (void)lie_gauge_set(s->metrics,s->telemetry->diagnostic_valid,d->valid?1:0);
    (void)lie_gauge_set(s->metrics,s->telemetry->diagnostic_host_cpu_valid,d->host_cpu_valid?1:0);
    for(unsigned i=0;i<8;++i)if(values[i]>seen[i])
        (void)lie_counter_add(s->metrics,s->telemetry->diagnostic_time[i],(double)(values[i]-seen[i])/1e9);
    for(unsigned i=0;i<6;++i)if(cpu[i]>cpu_seen[i])
        (void)lie_counter_add(s->metrics,s->telemetry->diagnostic_host_cpu[i],(double)(cpu[i]-cpu_seen[i])/1e9);
    for(unsigned i=0;i<4;++i){
        const lie_phase_throughput *p=&d->prefill_sizes[i],*old=&s->telemetry->diagnostics_seen.prefill_sizes[i];
        uint64_t v[]={p->calls,p->tokens,p->duration_ns},o[]={old->calls,old->tokens,old->duration_ns};
        for(unsigned k=0;k<3;++k)if(v[k]>o[k])
            (void)lie_counter_add(s->metrics,s->telemetry->diagnostic_bucket[i][k],(double)(v[k]-o[k])/(k==2?1e9:1));
    }
    for(unsigned i=0;i<2;++i){
        const lie_phase_throughput *p=&d->prefill_shapes[i],*old=&s->telemetry->diagnostics_seen.prefill_shapes[i];
        uint64_t v[]={p->calls,p->tokens,p->duration_ns},o[]={old->calls,old->tokens,old->duration_ns};
        for(unsigned k=0;k<3;++k)if(v[k]>o[k])
            (void)lie_counter_add(s->metrics,s->telemetry->diagnostic_shape[i][k],(double)(v[k]-o[k])/(k==2?1e9:1));
    }
    uint64_t now=s->telemetry->debug_pipeline?lie_monotonic_ns():0,calls=d->prefill.calls+d->decode.calls;
    if(s->telemetry->debug_pipeline&&d->enabled&&calls!=s->telemetry->pipeline_calls&&
       (force||!s->telemetry->pipeline_last_ns||now-s->telemetry->pipeline_last_ns>=UINT64_C(1000000000))){
        printf("LIE pipeline: owner other %.6f s | active wait %.6f s | decode gaps %.6f s (other executor %.6f s) | output blocked %.6f s | restore %.6f s | checkpoint %.6f s | %s; gaps/blocking overlap\n",
            (double)values[0]/1e9,(double)values[1]/1e9,(double)values[3]/1e9,
            (double)values[4]/1e9,(double)values[5]/1e9,(double)values[6]/1e9,(double)values[7]/1e9,d->valid?"enabled-interval totals":"INVALID timing");
        printf("LIE prefill detail: job %llu | last %u new tokens after %u context tokens | reused %u | selected chunk %u\n",
            (unsigned long long)d->last_prefill_job,d->last_prefill_tokens,d->last_prefill_context,d->last_prefill_cached,d->last_prefill_chunk);
        for(unsigned i=0;i<4;++i){const lie_phase_throughput *p=&d->prefill_sizes[i];double rate=0;
            if(lie_throughput_rate(p,false,&rate))printf("LIE prefill size %s: %llu calls | %llu tokens | %.6f s | avg %.2f t/s\n",
                lie_http_diagnostic_buckets[i],(unsigned long long)p->calls,(unsigned long long)p->tokens,(double)p->duration_ns/1e9,rate);}
        for(unsigned i=0;i<2;++i){const lie_phase_throughput *p=&d->prefill_shapes[i];double rate=0;
            if(lie_throughput_rate(p,false,&rate))printf("LIE prefill %s: %llu calls | %llu tokens | %.6f s | avg %.2f t/s\n",
                lie_http_diagnostic_shapes[i],(unsigned long long)p->calls,(unsigned long long)p->tokens,(double)p->duration_ns/1e9,rate);}
        s->telemetry->pipeline_last_ns=now;s->telemetry->pipeline_calls=calls;fflush(stdout);
    }
    s->telemetry->diagnostics_seen=*d;
}
static json_object *diagnostics_json(const lie_diagnostics_info *d){
    json_object *j=json_object_new_object();
    json_object_object_add(j,"scope",json_object_new_string("enabled_intervals; completed calls and owner turns; per-job gaps and blocked intervals overlap"));
    json_object_object_add(j,"enabled",json_object_new_boolean(d->enabled));
    json_object_object_add(j,"valid",json_object_new_boolean(d->valid));
    json_object_object_add(j,"host_cpu_valid",json_object_new_boolean(d->host_cpu_valid));
#define DIAG_FIELD(name) json_object_object_add(j,#name,json_object_new_uint64(d->name))
    DIAG_FIELD(owner_turns);DIAG_FIELD(owner_ns);DIAG_FIELD(owner_other_ns);
    DIAG_FIELD(owner_cpu_turns);DIAG_FIELD(owner_cpu_ns);
    DIAG_FIELD(owner_snapshot_cpu_ns);DIAG_FIELD(owner_prepare_cpu_ns);
    DIAG_FIELD(owner_steering_cpu_ns);DIAG_FIELD(owner_slot_scan_cpu_ns);
    DIAG_FIELD(owner_store_cpu_ns);
    DIAG_FIELD(poll_active_ns);DIAG_FIELD(poll_idle_ns);
    DIAG_FIELD(decode_gaps);DIAG_FIELD(decode_gap_ns);DIAG_FIELD(gap_other_service_ns);
    DIAG_FIELD(blocked_intervals);DIAG_FIELD(blocked_ns);
    DIAG_FIELD(last_prefill_tokens);DIAG_FIELD(last_prefill_context);
    DIAG_FIELD(last_prefill_cached);DIAG_FIELD(last_prefill_chunk);
    DIAG_FIELD(last_prefill_job);
#undef DIAG_FIELD
    json_object_object_add(j,"prefill",phase_throughput_json(&d->prefill));
    json_object_object_add(j,"decode",phase_throughput_json(&d->decode));
    json_object_object_add(j,"restore",phase_throughput_json(&d->restore));
    json_object_object_add(j,"capture",phase_throughput_json(&d->capture));
    json_object *sizes=json_object_new_object();
    for(unsigned i=0;i<4;++i)json_object_object_add(sizes,lie_http_diagnostic_buckets[i],phase_throughput_json(&d->prefill_sizes[i]));
    json_object_object_add(j,"prefill_sizes",sizes);
    json_object *shapes=json_object_new_object();
    for(unsigned i=0;i<2;++i)json_object_object_add(shapes,lie_http_diagnostic_shapes[i],phase_throughput_json(&d->prefill_shapes[i]));
    json_object_object_add(j,"prefill_shapes",shapes);return j;
}
void lie_http_telemetry_detail_update(lie_http_telemetry_view *s, bool force) {
    lie_preparation_info preparation;lie_preparation_info_init(&preparation);
    if(s->worker&&lie_core_preparation_snapshot(s->worker,&preparation,NULL)==LIE_OK)
        publish_preparation(s,&preparation,force);
    lie_loop_info loops;lie_loop_info_init(&loops);
    if(s->worker&&lie_core_loop_snapshot(s->worker,&loops,NULL)==LIE_OK)publish_loops(s,&loops);
    lie_completion_info completions;lie_completion_info_init(&completions);
    if(s->worker&&lie_core_completion_snapshot(s->worker,&completions,NULL)==LIE_OK)
        publish_completions(s,&completions);
    if(s->telemetry->diagnostics_enabled&&s->worker){
        lie_diagnostics_info diagnostics;lie_diagnostics_info_init(&diagnostics);
        if(lie_core_diagnostics_snapshot(s->worker,&diagnostics,NULL)==LIE_OK)
            publish_diagnostics(s,&diagnostics,force);
    }
}

void lie_http_telemetry_detail_json(lie_http_telemetry_view *s, json_object *j) {
    lie_diagnostics_info diagnostics;lie_diagnostics_info_init(&diagnostics);
    if(s->worker&&lie_core_diagnostics_snapshot(s->worker,&diagnostics,NULL)==LIE_OK){
        publish_diagnostics(s,&diagnostics,false);
        json_object_object_add(j,"diagnostics",diagnostics_json(&diagnostics));
    }else json_object_object_add(j,"diagnostics",NULL);
    lie_loop_info loops;lie_loop_info_init(&loops);
    if(s->worker&&lie_core_loop_snapshot(s->worker,&loops,NULL)==LIE_OK){
        publish_loops(s,&loops);json_object_object_add(j,"token_loops",loops_json(&loops));
    }else json_object_object_add(j,"token_loops",NULL);
    lie_completion_info completions;lie_completion_info_init(&completions);
    if(s->worker&&lie_core_completion_snapshot(s->worker,&completions,NULL)==LIE_OK){
        publish_completions(s,&completions);json_object_object_add(j,"completions",completions_json(&completions));
    }else json_object_object_add(j,"completions",NULL);
    lie_prompt_budget_info budget;lie_prompt_budget_info_init(&budget);
    if(s->worker&&lie_core_prompt_budget_snapshot(s->worker,&budget,NULL)==LIE_OK)
        json_object_object_add(j,"prompt_budget",lie_http_prompt_budget_json(&budget));
    else json_object_object_add(j,"prompt_budget",NULL);
    lie_preparation_info preparation;lie_preparation_info_init(&preparation);
    if(s->worker&&lie_core_preparation_snapshot(s->worker,&preparation,NULL)==LIE_OK){
        publish_preparation(s,&preparation,false);
        json_object_object_add(j,"preparation",preparation_json(&preparation));
    }else json_object_object_add(j,"preparation",NULL);
}
