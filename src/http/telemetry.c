/* SPDX-License-Identifier: MIT */
#include "telemetry.h"
#include "telemetry_state.h"
#include "json_text.h"
#include "output_policy.h"
#include "lie/rope.h"
#include "lie/state.h"
#include <stdio.h>
#include <string.h>

static bool telemetry_ready(const lie_http_telemetry_view *s) {
    if (!s->worker || s->stopping) return false;
    lie_worker_info info;
    lie_worker_snapshot(s->worker, &info);
    return info.state == LIE_READY;
}

static void publish_diagnostics(lie_http_telemetry_view *, const lie_diagnostics_info *, bool);
static void publish_loops(lie_http_telemetry_view *, const lie_loop_info *);
static void publish_completions(lie_http_telemetry_view *, const lie_completion_info *);

void lie_http_telemetry_configure_view(lie_http_telemetry_view *s, bool timings, bool pipeline,
                                  bool loops, bool completions, bool diagnostics) {
    s->telemetry->debug_timings = timings;
    s->telemetry->debug_pipeline = pipeline;
    s->telemetry->debug_loops = loops || pipeline;
    s->telemetry->debug_completions = completions || pipeline;
    s->telemetry->diagnostics_enabled = diagnostics;
}

void lie_http_telemetry_response_view(lie_http_telemetry_view *s, size_t method, int code, uint64_t started_ns) {
    if (method >= 3) method = 2;
    const size_t status = code < 400 ? 0 : code < 500 ? 1 : 2;
    (void)lie_timer_record(s->metrics, s->telemetry->http[method][status],
                           (double)(lie_monotonic_ns() - started_ns) / 1e9);
}

void lie_http_telemetry_reject_view(lie_http_telemetry_view *s, lie_http_rejection reason) {
    lie_meter meter = reason == LIE_HTTP_REJECT_INVALID ? s->telemetry->rejected_invalid
                    : reason == LIE_HTTP_REJECT_CAPACITY ? s->telemetry->rejected_capacity
                    : s->telemetry->rejected;
    (void)lie_counter_add(s->metrics, meter, 1);
}

void lie_http_telemetry_tool_error_view(lie_http_telemetry_view *s) {
    (void)lie_counter_add(s->metrics, s->telemetry->tool_errors, 1);
}

void lie_http_telemetry_connections_view(lie_http_telemetry_view *s, size_t active) {
    (void)lie_gauge_set(s->metrics, s->telemetry->connections_meter, (double)active);
}

void lie_http_telemetry_tick_view(lie_http_telemetry_view *s, uint64_t now_ns) {
    (void)lie_gauge_set(s->metrics, s->telemetry->uptime,
                        (double)(now_ns - s->started) / 1e9);
    (void)lie_gauge_set(s->metrics, s->telemetry->ready, telemetry_ready(s) ? 1 : 0);
    if (!s->worker) return;
    lie_worker_info info;
    lie_worker_snapshot(s->worker, &info);
    lie_http_update_throughput_view(s, false);
    if (info.generated_tokens > s->telemetry->generated_seen) {
        (void)lie_counter_add(s->metrics, s->telemetry->tokens,
                              (double)(info.generated_tokens - s->telemetry->generated_seen));
        s->telemetry->generated_seen = info.generated_tokens;
    }
    if (info.generated_reasoning_tokens > s->telemetry->reasoning_seen) {
        (void)lie_counter_add(s->metrics, s->telemetry->reasoning_tokens,
                              (double)(info.generated_reasoning_tokens - s->telemetry->reasoning_seen));
        s->telemetry->reasoning_seen = info.generated_reasoning_tokens;
    }
    const uint64_t values[] = {info.reasoning_only_stops, info.length_in_reasoning,
                               info.length_in_answer, info.forced_reasoning_tokens};
    bool changed = false;
    for (unsigned i = 0; i < 4; ++i) if (values[i] > s->telemetry->reasoning_diagnostics_seen[i]) {
        (void)lie_counter_add(s->metrics, s->telemetry->reasoning_diagnostics[i],
                              (double)(values[i] - s->telemetry->reasoning_diagnostics_seen[i]));
        s->telemetry->reasoning_diagnostics_seen[i] = values[i];
        changed = true;
    }
    if (changed && s->telemetry->debug_timings) {
        printf("LIE reasoning: thought-only stops %llu | length in reasoning %llu | length in answer %llu | forced close tokens %llu | totals since core creation\n",
               (unsigned long long)values[0], (unsigned long long)values[1],
               (unsigned long long)values[2], (unsigned long long)values[3]);
        fflush(stdout);
    }
}

void lie_http_telemetry_worker_event_view(lie_http_telemetry_view *s, const lie_worker_info *info) {
    uint64_t settled = info->completed_requests + info->cancelled_requests + info->failed_requests;
    lie_http_update_throughput_view(s, settled != s->telemetry->settled_seen || info->state == LIE_STOPPED);
    s->telemetry->settled_seen = settled;
    (void)lie_gauge_set(s->metrics, s->telemetry->ready, telemetry_ready(s) ? 1 : 0);
}

static const char *worker_state(lie_worker_state state) {
    switch (state) {
        case LIE_LOADING:return "LOADING"; case LIE_READY:return "READY";
        case LIE_FAILED:return "FAILED"; case LIE_STOPPING:return "STOPPING";
        case LIE_STOPPED:return "STOPPED";
    }
    return "UNKNOWN";
}
json_object *lie_http_backend_json_view(lie_http_telemetry_view *s) {
    if (!s->worker) return NULL;
    lie_worker_info info; lie_worker_snapshot(s->worker,&info);
    json_object *b=json_object_new_object();
    json_object_object_add(b,"engine",json_object_new_string(lie_backend_name()));
    json_object_object_add(b,"source_pin",json_object_new_string(lie_backend_source_pin()));
    json_object_object_add(b,"build_id",json_object_new_string(LIE_BUILD_ID));
    json_object_object_add(b,"ownership",json_object_new_string(lie_backend_ownership()));
    json_object_object_add(b,"dense_sampling",json_object_new_string(lie_backend_dense_sampling()));
    json_object_object_add(b,"state",json_object_new_string(worker_state(info.state)));
    json_object_object_add(b,"model",json_object_new_string(s->model_id));
    json_object_object_add(b,"synthetic",json_object_new_boolean(lie_backend_is_synthetic()));
    json_object_object_add(b,"hardware_qualified",json_object_new_boolean(false));
    json_object_object_add(b,"native_batching",json_object_new_boolean(info.model.native_batch_capacity>1));
    json_object_object_add(b,"native_batch_capacity",json_object_new_int64(info.model.native_batch_capacity));
    json_object_object_add(b,"tools",json_object_new_boolean(true));
    json_object_object_add(b,"tool_streaming",json_object_new_string("buffered-complete-turn"));
    json_object_object_add(b,"context_tokens",json_object_new_int64(info.model.context_tokens));
    json_object_object_add(b,"rope_scaling",json_object_new_string(lie_rope_profile_name(info.rope_profile)));
    json_object_object_add(b, "max_output_tokens",
                           json_object_new_int64(lie_http_worker_output_policy_limit(s->worker)));
    json_object_object_add(b,"max_request_bytes",json_object_new_int64(LIE_CHAT_BODY_BYTES));
    json_object_object_add(b,"max_messages",json_object_new_int64(LIE_CHAT_MAX_MESSAGES));
    json_object_object_add(b,"vision",json_object_new_boolean(info.vision.max_images!=0));
    json_object_object_add(b,"max_images",json_object_new_int64(info.vision.max_images));
    json_object_object_add(b,"mtp",json_object_new_boolean(info.model.speculative_supported!=0));
    json_object_object_add(b,"max_decode_output_tokens",json_object_new_int64(info.model.speculative_supported?info.mtp.max_output_tokens:1));
    json_object_object_add(b,"snapshot_restore",json_object_new_boolean(false));
    json_object_object_add(b,"prefix_state",json_object_new_boolean(lie_backend_prefix_state_supported()&&(!info.model.speculative_supported||info.mtp.prefix_state_supported)&&(!info.vision.max_images||info.vision.prefix_state_supported)));
    json_object_object_add(b,"state_format",json_object_new_string(lie_backend_state_format()));
    lie_steering_model_info steering={.abi_version=LIE_STEERING_MODEL_ABI,.struct_bytes=sizeof(steering)};
    if(lie_worker_steering_snapshot(s->worker,&steering,NULL)==LIE_OK){
        json_object *direction=json_object_new_object();char file[65]={0},scope[65]={0};
        if(steering.admitted)for(unsigned k=0;k<32;++k){
            snprintf(file+2*k,3,"%02x",steering.bank.file_sha256[k]);
            snprintf(scope+2*k,3,"%02x",steering.bank.scope_sha256[k]);}
        json_object_object_add(direction,"admitted",json_object_new_boolean(steering.admitted));
        json_object_object_add(direction,"ffn",json_object_new_double(steering.defaults.ffn));
        json_object_object_add(direction,"attention",json_object_new_double(steering.defaults.attention));
        json_object_object_add(direction,"host_vector_bytes",json_object_new_uint64(steering.bank.bytes));
        json_object_object_add(direction,"device_vector_bytes",json_object_new_uint64(steering.device_vector_bytes));
        json_object_object_add(direction,"bank_file_sha256",json_object_new_string(file));
        json_object_object_add(direction,"bank_scope_sha256",json_object_new_string(scope));
        json_object_object_add(direction,"prefix_state_supported",json_object_new_boolean(steering.prefix_state_supported));
        json_object_object_add(direction,"scope",json_object_new_string("model_admission_vector_data_excludes_allocator_overhead_and_workspaces"));
        json_object_object_add(b,"steering",direction);
    }
    json_object_object_add(b,"error",info.error[0]?json_object_new_string(info.error):NULL);
    return b;
}
static json_object *executor_json(const lie_worker_info *i) {
    json_object *o=json_object_new_object();
    json_object_object_add(o,"scope",json_object_new_string("owner_dispatch_intervals"));
    json_object_object_add(o,"phase",json_object_new_string(i->executor_phase==LIE_EXECUTOR_PREFILL?"prefill":
                                                         i->executor_phase==LIE_EXECUTOR_DECODE?"decode":
                                                         i->executor_phase==LIE_EXECUTOR_CAPTURE?"capture":
                                                         i->executor_phase==LIE_EXECUTOR_RESTORE?"restore":"none"));
    json_object_object_add(o,"prefill_started",json_object_new_uint64(i->prefill_started));
    json_object_object_add(o,"prefill_returned",json_object_new_uint64(i->prefill_returned));
    json_object_object_add(o,"decode_started",json_object_new_uint64(i->decode_started));
    json_object_object_add(o,"decode_returned",json_object_new_uint64(i->decode_returned));
    json_object_object_add(o,"mtp_drafted_tokens",json_object_new_uint64(i->mtp_drafted));
    json_object_object_add(o,"mtp_accepted_tokens",json_object_new_uint64(i->mtp_accepted));
    json_object_object_add(o,"decode_batches",json_object_new_uint64(i->decode_batches));
    json_object_object_add(o,"decode_batch_rows",json_object_new_uint64(i->decode_batch_rows));
    json_object_object_add(o,"decode_single_calls",json_object_new_uint64(i->decode_single_calls));
    json_object_object_add(o,"cancel_during_prefill",json_object_new_uint64(i->cancel_during_prefill));
    json_object_object_add(o,"cancel_during_decode",json_object_new_uint64(i->cancel_during_decode));
    return o;
}
static json_object *prefix_cache_json(const lie_prefix_cache_info *i,const lie_store_info *ssd,const lie_cache_policy *p) {
    json_object *o=json_object_new_object();
    json_object_object_add(o,"kind",json_object_new_string("ram-prefix-checkpoints"));
    json_object_object_add(o,"enabled",json_object_new_boolean(i->budget_bytes!=0));
    json_object_object_add(o,"ssd_enabled",json_object_new_boolean(ssd->enabled));
    json_object_object_add(o,"retention_policy",json_object_new_string(i->utility_policy?"ds4-time-token-byte-utility-v1":"lru"));
    json_object_object_add(o,"checkpoint_compression",json_object_new_boolean(i->compression_enabled));
    json_object_object_add(o,"checkpoint_codec",json_object_new_string(lie_state_compression_codec()));
    json_object *policy=json_object_new_object();
    json_object_object_add(policy,"kind",json_object_new_string(p->enabled?"ds4":"legacy"));
    json_object_object_add(policy,"text_prefix",json_object_new_boolean(p->text_prefix));
    json_object_object_add(policy,"capture_finish",json_object_new_boolean(p->capture_finish));
#define POLICY_FIELD(name) json_object_object_add(policy,#name,json_object_new_uint64(p->name))
    POLICY_FIELD(min_tokens);POLICY_FIELD(cold_max_tokens);POLICY_FIELD(continued_interval_tokens);
    POLICY_FIELD(boundary_trim_tokens);POLICY_FIELD(boundary_align_tokens);
#undef POLICY_FIELD
    json_object_object_add(o,"checkpoint_policy",policy);
    json_object *disk=json_object_new_object();
    json_object_object_add(disk,"enabled",json_object_new_boolean(ssd->enabled));
    json_object_object_add(disk,"retention_policy",json_object_new_string(ssd->utility_policy?"ds4-time-token-byte-utility-v1":"lru"));
    json_object_object_add(disk,"checkpoint_compression",json_object_new_boolean(ssd->compression_enabled));
    json_object_object_add(disk,"checkpoint_codec",json_object_new_string(lie_state_compression_codec()));
#define SSD_FIELD(name) json_object_object_add(disk,#name,json_object_new_uint64(ssd->name))
    SSD_FIELD(quota_bytes);SSD_FIELD(disk_bytes);SSD_FIELD(allocated_bytes);SSD_FIELD(staging_budget_bytes);
    SSD_FIELD(index_bytes);SSD_FIELD(index_budget_bytes);
    SSD_FIELD(staging_bytes);SSD_FIELD(peak_staging_bytes);SSD_FIELD(entries);SSD_FIELD(pending);
    SSD_FIELD(lookups);SSD_FIELD(hits);SSD_FIELD(misses);SSD_FIELD(writes);SSD_FIELD(evictions);SSD_FIELD(skipped);
    SSD_FIELD(errors);SSD_FIELD(cancelled);SSD_FIELD(read_bytes);SSD_FIELD(written_bytes);SSD_FIELD(read_ns);SSD_FIELD(write_ns);
#undef SSD_FIELD
    json_object_object_add(o,"ssd",disk);
    json_object_object_add(o,"accounting",json_object_new_string("payload, descriptors and metadata; index separately bounded; excludes allocator/driver overhead"));
#define CACHE_FIELD(name) json_object_object_add(o,#name,json_object_new_uint64(i->name))
    CACHE_FIELD(budget_bytes);CACHE_FIELD(retained_bytes);CACHE_FIELD(peak_retained_bytes);
    CACHE_FIELD(index_bytes);CACHE_FIELD(index_budget_bytes);
    CACHE_FIELD(lookups);CACHE_FIELD(hits);CACHE_FIELD(misses);CACHE_FIELD(reused_tokens);
    CACHE_FIELD(captures);CACHE_FIELD(evictions);CACHE_FIELD(skipped);CACHE_FIELD(entries);
    CACHE_FIELD(expanded_bytes);CACHE_FIELD(compression_attempts);CACHE_FIELD(compressed_captures);
#undef CACHE_FIELD
    return o;
}
/* Only the core owns timing and rate arithmetic. Wall time here throttles
 * printing; it never contributes to a throughput numerator or denominator. */
static void publish_throughput(lie_http_telemetry_view *s, const lie_throughput_info *info, bool force) {
    const lie_phase_throughput *phase[]={&info->prefill,&info->decode};
    const lie_phase_throughput *seen[]={&s->telemetry->throughput_seen.prefill,&s->telemetry->throughput_seen.decode};
    uint64_t now=s->telemetry->debug_timings?lie_monotonic_ns():0;
    bool print=s->telemetry->debug_timings&&(force||!s->telemetry->debug_last_ns||
        (now>=s->telemetry->debug_last_ns&&now-s->telemetry->debug_last_ns>=UINT64_C(1000000000)));
    bool printed=false;
    for(unsigned n=0;n<2;++n){
        const lie_phase_throughput *p=phase[n]; double mean=0,chunk=0;
        bool mean_valid=lie_throughput_rate(p,false,&mean);
        bool chunk_valid=lie_throughput_rate(p,true,&chunk);
        if(p->tokens>seen[n]->tokens)
            (void)lie_counter_add(s->metrics,s->telemetry->phase_tokens[n],(double)(p->tokens-seen[n]->tokens));
        if(p->duration_ns>seen[n]->duration_ns)
            (void)lie_counter_add(s->metrics,s->telemetry->phase_duration[n],(double)(p->duration_ns-seen[n]->duration_ns)/1e9);
        if(mean_valid)(void)lie_gauge_set(s->metrics,s->telemetry->phase_mean[n],mean);
        else (void)lie_gauge_unset(s->metrics,s->telemetry->phase_mean[n]);
        if(chunk_valid)(void)lie_gauge_set(s->metrics,s->telemetry->phase_chunk[n],chunk);
        else (void)lie_gauge_unset(s->metrics,s->telemetry->phase_chunk[n]);
        if(print&&p->calls!=s->telemetry->debug_calls[n]){
            char current[64]="n/a",average[64]="n/a";
            if(chunk_valid)snprintf(current,sizeof(current),"%.2f t/s",chunk);
            if(mean_valid)snprintf(average,sizeof(average),"%.2f t/s",mean);
            printf("LIE %s: chunk %s | avg %s | tokens %llu | calls %llu | time %.3f s | failures %llu",
                n?"decode":"prefill",current,average,(unsigned long long)p->tokens,
                (unsigned long long)p->calls,(double)p->duration_ns/1e9,(unsigned long long)p->failed_calls);
            if(!n)printf(" | cached %llu%s",(unsigned long long)info->cached_tokens,
                info->cache_count_valid?"":" (invalid count)");
            puts(" | executor time; avg since core creation");
            s->telemetry->debug_calls[n]=p->calls;printed=true;
        }
    }
    s->telemetry->throughput_seen=*info;
    if(printed){s->telemetry->debug_last_ns=now;fflush(stdout);}
}
static bool read_throughput(lie_http_telemetry_view *s,lie_throughput_info *info){
    lie_throughput_info_init(info);
    return s->worker&&lie_core_throughput_snapshot(s->worker,info,NULL)==LIE_OK;
}
void lie_http_update_throughput_view(lie_http_telemetry_view *s,bool force){
    lie_throughput_info info;
    if(read_throughput(s,&info))publish_throughput(s,&info,force);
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
static json_object *phase_throughput_json(const lie_phase_throughput *p){
    json_object *j=json_object_new_object();
#define PHASE_FIELD(name) json_object_object_add(j,#name,json_object_new_uint64(p->name))
    PHASE_FIELD(calls);PHASE_FIELD(tokens);PHASE_FIELD(duration_ns);PHASE_FIELD(failed_calls);
    PHASE_FIELD(chunk_calls);PHASE_FIELD(chunk_tokens);PHASE_FIELD(chunk_ns);
#undef PHASE_FIELD
    json_object_object_add(j,"valid",json_object_new_boolean(p->valid));
    double rate;
    json_object_object_add(j,"instant_tokens_per_second",lie_throughput_rate(p,true,&rate)?json_object_new_double(rate):NULL);
    json_object_object_add(j,"mean_tokens_per_second",lie_throughput_rate(p,false,&rate)?json_object_new_double(rate):NULL);
    return j;
}
static json_object *throughput_json(const lie_throughput_info *info){
    json_object *j=json_object_new_object();
    json_object_object_add(j,"scope",json_object_new_string("completed_executor_calls"));
    json_object_object_add(j,"mean_scope",json_object_new_string("core_lifetime"));
    json_object_object_add(j,"instant_scope",json_object_new_string("current_one_second_service_chunk"));
    json_object_object_add(j,"prefill",phase_throughput_json(&info->prefill));
    json_object_object_add(j,"decode",phase_throughput_json(&info->decode));
    json_object_object_add(j,"cached_tokens",json_object_new_uint64(info->cached_tokens));
    json_object_object_add(j,"cache_count_valid",json_object_new_boolean(info->cache_count_valid));
    return j;
}
static const char *const pipeline_phase_names[]={"owner.other", "poll.active", "poll.idle",
    "decode.gap", "gap.other_service", "output.blocked", "cache.restore", "cache.capture"};
static const char *const host_cpu_phase_names[]={"turn","snapshot","prepare","steering","slot_scan","store"};
static const char *const diagnostic_buckets[]={"1-32", "33-128", "129-512", "513+"};
static const char *const diagnostic_shapes[]={"full_chunk","remainder"};
static const char *const completion_kinds[]={"empty_open","empty_closed","empty_no_reasoning","stop_token_known","stop_token_unknown"};
static const char *completion_finish(lie_job_finish f){
    const char *names[]={"none","stop","length","cancel","invalid","backend"};
    return f>=LIE_FINISH_NONE&&f<=LIE_FINISH_BACKEND?names[f]:"unknown";
}
static void completion_counts(const lie_completion_info *i,uint64_t v[5]){
    v[0]=i->empty_open;v[1]=i->empty_closed;v[2]=i->empty_no_reasoning;
    v[3]=i->stop_token_known;v[4]=i->stop_token_unknown;
}
static void publish_completions(lie_http_telemetry_view *s,const lie_completion_info *i){
    uint64_t v[5],old[5];completion_counts(i,v);completion_counts(&s->telemetry->completions_seen,old);
    for(unsigned k=0;k<5;++k)if(v[k]>old[k])
        (void)lie_counter_add(s->metrics,s->telemetry->completion_counters[k],(double)(v[k]-old[k]));
    if(s->telemetry->debug_completions&&i->retired_jobs!=s->telemetry->completions_seen.retired_jobs){
        const lie_job_completion_info *r=&i->last;char token[32]="unavailable";
        if(r->terminal_token>=0)snprintf(token,sizeof(token),"%d",r->terminal_token);
        printf("LIE completion: job %llu | finish %s | output %u | reasoning %u (%s) | close marker %s | pending close bytes %u | answer %s | stop string %s | terminal token %s | retired total %llu; latest snapshot\n",
            (unsigned long long)r->job_id,completion_finish(r->finish),r->output_tokens,r->reasoning_tokens,
            r->reasoning_open?"open":r->thinking?"closed":"disabled",r->close_seen?"seen":"not seen",
            r->pending_close_bytes,r->has_answer?"present":"empty",r->stop_string?"matched":"none",token,
            (unsigned long long)i->retired_jobs);fflush(stdout);
    }
    s->telemetry->completions_seen=*i;
}
static json_object *completions_json(const lie_completion_info *i){
    json_object *j=json_object_new_object();uint64_t values[5];completion_counts(i,values);
    json_object_object_add(j,"retired_jobs",json_object_new_uint64(i->retired_jobs));
    for(unsigned k=0;k<5;++k)json_object_object_add(j,completion_kinds[k],json_object_new_uint64(values[k]));
    json_object *last=NULL;
    if(i->last.retired){
        const lie_job_completion_info *r=&i->last;last=json_object_new_object();
        json_object_object_add(last,"finish",json_object_new_string(completion_finish(r->finish)));
#define COMPLETE_UINT(name) json_object_object_add(last,#name,json_object_new_uint64(r->name))
        COMPLETE_UINT(job_id);COMPLETE_UINT(output_tokens);COMPLETE_UINT(reasoning_tokens);COMPLETE_UINT(pending_close_bytes);
#undef COMPLETE_UINT
#define COMPLETE_BOOL(name) json_object_object_add(last,#name,json_object_new_boolean(r->name))
        COMPLETE_BOOL(thinking);COMPLETE_BOOL(reasoning_open);COMPLETE_BOOL(close_seen);COMPLETE_BOOL(has_answer);COMPLETE_BOOL(stop_string);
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
                diagnostic_buckets[i],(unsigned long long)p->calls,(unsigned long long)p->tokens,(double)p->duration_ns/1e9,rate);}
        for(unsigned i=0;i<2;++i){const lie_phase_throughput *p=&d->prefill_shapes[i];double rate=0;
            if(lie_throughput_rate(p,false,&rate))printf("LIE prefill %s: %llu calls | %llu tokens | %.6f s | avg %.2f t/s\n",
                diagnostic_shapes[i],(unsigned long long)p->calls,(unsigned long long)p->tokens,(double)p->duration_ns/1e9,rate);}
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
    for(unsigned i=0;i<4;++i)json_object_object_add(sizes,diagnostic_buckets[i],phase_throughput_json(&d->prefill_sizes[i]));
    json_object_object_add(j,"prefill_sizes",sizes);
    json_object *shapes=json_object_new_object();
    for(unsigned i=0;i<2;++i)json_object_object_add(shapes,diagnostic_shapes[i],phase_throughput_json(&d->prefill_shapes[i]));
    json_object_object_add(j,"prefill_shapes",shapes);return j;
}
char *lie_http_llm_json_view(lie_http_telemetry_view *s) {
    json_object *j=json_object_new_object();
    json_object_object_add(j,"schema",json_object_new_string("synapse-lie.llm.v1"));
    json_object_object_add(j,"ready",json_object_new_boolean(telemetry_ready(s)));
    json_object_object_add(j,"backend",lie_http_backend_json_view(s));
    json_object *scheduler=NULL;
    if (s->worker) {
        lie_worker_info info; lie_worker_snapshot(s->worker,&info);
        json_object_object_add(j,"cache",prefix_cache_json(&info.cache,&info.ssd,&info.cache_policy));
        scheduler=json_object_new_object();
        json_object_object_add(scheduler,"mode",json_object_new_string("single-owner-reactive-ready-batch"));
        json_object_object_add(scheduler,"queued",json_object_new_int(info.queued));
        json_object_object_add(scheduler,"active",json_object_new_int(info.active));
        json_object_object_add(scheduler,"output_blocked",json_object_new_int(info.output_blocked));
        json_object_object_add(scheduler,"executor",executor_json(&info));
        json_object_object_add(scheduler,"max_active",json_object_new_int(s->max_active));
        json_object_object_add(scheduler,"admission_capacity",json_object_new_int(LIE_WORKER_JOBS));
        json_object_object_add(scheduler,"generated_tokens",json_object_new_uint64(info.generated_tokens));
        json_object_object_add(
            scheduler, "reasoning_tokens",
            json_object_new_uint64(info.generated_reasoning_tokens));
        json_object_object_add(scheduler,"completed",json_object_new_uint64(info.completed_requests));
        json_object_object_add(scheduler,"cancelled",json_object_new_uint64(info.cancelled_requests));
        json_object_object_add(scheduler,"failed",json_object_new_uint64(info.failed_requests));
        json_object_object_add(scheduler,"output_validation_errors",json_object_new_uint64(info.output_validation_errors));
#define REASONING_FIELD(name) json_object_object_add(scheduler,#name,json_object_new_uint64(info.name))
        REASONING_FIELD(reasoning_only_stops); REASONING_FIELD(length_in_reasoning);
        REASONING_FIELD(length_in_answer); REASONING_FIELD(forced_reasoning_tokens);
#undef REASONING_FIELD
    }
    json_object_object_add(j,"scheduler",scheduler);
    if(!s->worker)json_object_object_add(j,"cache",NULL);
    lie_throughput_info throughput;
    if(read_throughput(s,&throughput)){
        publish_throughput(s,&throughput,false);
        json_object_object_add(j,"throughput",throughput_json(&throughput));
    }else json_object_object_add(j,"throughput",NULL);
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
    const char *unknown[]={"memory","speculation","latency"};
    for (size_t i=0;i<sizeof(unknown)/sizeof(*unknown);++i) json_object_object_add(j,unknown[i],NULL);
    return lie_http_json_text(j);
}
bool lie_http_init_metrics_view(lie_http_telemetry_view *s) {
    lie_metric_spec spec = {"runtime.uptime", "Runtime uptime", "seconds", LIE_GAUGE, NULL, 0};
    if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->telemetry->uptime)) return false;
    spec = (lie_metric_spec){"runtime.ready", "Model and executor ready", NULL, LIE_GAUGE, NULL, 0};
    if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->telemetry->ready)) return false;
    spec = (lie_metric_spec){"http.connections.active", "Open HTTP connections", NULL, LIE_GAUGE, NULL, 0};
    if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->telemetry->connections_meter)) return false;
    spec = (lie_metric_spec){"llm.requests.rejected", "Requests refused before inference", NULL, LIE_COUNTER, NULL, 0};
    lie_tag tag = {"reason", "backend_unavailable"};
    if (lie_metrics_register(s->metrics, &spec, &tag, 1, &s->telemetry->rejected)) return false;
    tag.value="queue_full";
    if (lie_metrics_register(s->metrics,&spec,&tag,1,&s->telemetry->rejected_capacity)) return false;
    tag.value="invalid_request";
    if (lie_metrics_register(s->metrics,&spec,&tag,1,&s->telemetry->rejected_invalid)) return false;
    spec = (lie_metric_spec){"llm.responses.tool_errors", "Completed model outputs rejected by tool protocol validation", NULL, LIE_COUNTER, NULL, 0};
    if (lie_metrics_register(s->metrics,&spec,NULL,0,&s->telemetry->tool_errors)) return false;
    spec = (lie_metric_spec){"llm.tokens.generated", "Confirmed generated tokens", "tokens", LIE_COUNTER, NULL, 0};
    if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->telemetry->tokens)) return false;
    spec = (lie_metric_spec){
        "llm.tokens.reasoning",
        "Confirmed generated tokens selected in reasoning frames",
        "tokens",
        LIE_COUNTER,
        NULL,
        0};
    if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->telemetry->reasoning_tokens))
      return false;
    const char *diagnostic_names[] = {"llm.responses.reasoning_only", "llm.responses.length_reasoning",
        "llm.responses.length_answer", "llm.tokens.reasoning_forced"};
    const char *diagnostic_help[] = {"Natural stops with reasoning but no answer bytes",
        "Output limits reached during reasoning", "Output limits reached during answer",
        "Confirmed forced reasoning-close tokens, included in generated tokens"};
    for (unsigned i = 0; i < 4; ++i) {
      spec = (lie_metric_spec){diagnostic_names[i], diagnostic_help[i], NULL, LIE_COUNTER, NULL, 0};
      if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->telemetry->reasoning_diagnostics[i])) return false;
    }
    const char *loop_names[]={"llm.loop.tokens","llm.loop.jobs","llm.loop.episodes","llm.loop.stopped","llm.loop.reasoning","llm.loop.answer"};
    const char *loop_help[]={"Accepted output IDs observed for exact repetition","Jobs with a suspected token loop","Distinct consecutive repetition episodes","Jobs cancelled by explicit loop stop policy","Episodes detected during reasoning","Episodes detected during answer"};
    for(unsigned i=0;i<6;++i){
      spec=(lie_metric_spec){loop_names[i],loop_help[i],NULL,LIE_COUNTER,NULL,0};
      if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->telemetry->loop_counters[i]))return false;
    }
    const char *loop_gauges[]={"llm.loop.last.period","llm.loop.last.repetitions","llm.loop.last.tokens"};
    for(unsigned i=0;i<3;++i){
      spec=(lie_metric_spec){loop_gauges[i],"Latest detected exact repetition; absent before first hit",NULL,LIE_GAUGE,NULL,0};
      if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->telemetry->loop_last[i])||
         lie_gauge_unset(s->metrics,s->telemetry->loop_last[i]))return false;
    }
    for(unsigned n=0;n<2;++n){
        const char *phase=n?"decode":"prefill";
        const char *suffix[]={"tokens","duration","throughput","throughput.instant"};
        const char *description[]={"Confirmed executor tokens; prefill excludes restored prefixes",
            "Completed executor call time; shared batch duration counted once",
            "Total confirmed tokens / total executor time since core creation",
            "Confirmed tokens / executor time in the current service chunk"};
        lie_meter *meter[]={&s->telemetry->phase_tokens[n],&s->telemetry->phase_duration[n],&s->telemetry->phase_mean[n],&s->telemetry->phase_chunk[n]};
        const char *unit[]={"tokens","seconds","tokens_per_second","tokens_per_second"};
        for(unsigned k=0;k<4;++k){
            char name[64];snprintf(name,sizeof(name),"llm.%s.%s",phase,suffix[k]);
            spec=(lie_metric_spec){name,description[k],unit[k],k<2?LIE_COUNTER:LIE_GAUGE,NULL,0};
            if(lie_metrics_register(s->metrics,&spec,NULL,0,meter[k]))return false;
            if(k>=2&&lie_gauge_unset(s->metrics,*meter[k]))return false;
        }
    }
    spec=(lie_metric_spec){"llm.diagnostic.enabled","Optional shared core diagnostics enabled","",LIE_GAUGE,NULL,0};
    if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->telemetry->diagnostic_enabled))return false;
    spec=(lie_metric_spec){"llm.diagnostic.valid","Shared diagnostic clocks and counters remain exact","",LIE_GAUGE,NULL,0};
    if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->telemetry->diagnostic_valid))return false;
    spec=(lie_metric_spec){"llm.diagnostic.host_cpu.valid","Owner thread CPU diagnostic clock remains exact","",LIE_GAUGE,NULL,0};
    if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->telemetry->diagnostic_host_cpu_valid))return false;
    for(unsigned i=0;i<8;++i){
        spec=(lie_metric_spec){"llm.diagnostic.time","Completed enabled intervals; per-job gaps and blocking overlap","seconds",LIE_COUNTER,NULL,0};
        lie_tag phase={"phase",pipeline_phase_names[i]};
        if(lie_metrics_register(s->metrics,&spec,&phase,1,&s->telemetry->diagnostic_time[i]))return false;}
    for(unsigned i=0;i<6;++i){
        spec=(lie_metric_spec){"llm.diagnostic.host_cpu.time",
            "Owner thread CPU time in enabled intervals; phase observations are non-additive",
            "seconds",LIE_COUNTER,NULL,0};
        lie_tag phase={"phase",host_cpu_phase_names[i]};
        if(lie_metrics_register(s->metrics,&spec,&phase,1,&s->telemetry->diagnostic_host_cpu[i]))return false;}
    for(unsigned i=0;i<4;++i)for(unsigned k=0;k<3;++k){
        const char *names[]={"llm.diagnostic.prefill.calls","llm.diagnostic.prefill.tokens","llm.diagnostic.prefill.duration"};
        spec=(lie_metric_spec){names[k],"Prefill grouped by new input size per executor call",k==2?"seconds":k==1?"tokens":"calls",LIE_COUNTER,NULL,0};
        lie_tag tag={"input_tokens",diagnostic_buckets[i]};
        if(lie_metrics_register(s->metrics,&spec,&tag,1,&s->telemetry->diagnostic_bucket[i][k]))return false;
    }
    for(unsigned i=0;i<5;++i){
        spec=(lie_metric_spec){"llm.completion.observations","Natural-stop observations from the shared core","responses",LIE_COUNTER,NULL,0};
        lie_tag tag={"kind",completion_kinds[i]};
        if(lie_metrics_register(s->metrics,&spec,&tag,1,&s->telemetry->completion_counters[i]))return false;
    }
    for(unsigned i=0;i<2;++i)for(unsigned k=0;k<3;++k){
        const char *names[]={"llm.diagnostic.prefill_shape.calls","llm.diagnostic.prefill_shape.tokens","llm.diagnostic.prefill_shape.duration"};
        spec=(lie_metric_spec){names[k],"Prefill grouped by configured full chunk versus remainder",k==2?"seconds":k==1?"tokens":"calls",LIE_COUNTER,NULL,0};
        lie_tag tag={"shape",diagnostic_shapes[i]};
        if(lie_metrics_register(s->metrics,&spec,&tag,1,&s->telemetry->diagnostic_shape[i][k]))return false;
    }
    double buckets[] = {.001, .01, .1, 1, 5};
    spec = (lie_metric_spec){"http.server.requests", "Connection acceptance to response enqueue; not write completion", "seconds", LIE_TIMER, buckets, 5};
    const char *methods[] = {"GET", "POST", "OTHER"}, *statuses[] = {"2xx", "4xx", "5xx"};
    for (size_t m = 0; m < 3; ++m) for (size_t st = 0; st < 3; ++st) {
        lie_tag tags[] = {{"method", methods[m]}, {"status", statuses[st]}};
        if (lie_metrics_register(s->metrics, &spec, tags, 2, &s->telemetry->http[m][st])) return false;
    }
    return true;
}
