/* SPDX-License-Identifier: MIT */
#include "telemetry.h"
#include "telemetry_state.h"
#include "telemetry_detail.h"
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
    lie_generation_policy sampling_policy;
    lie_generation_policy_init(&sampling_policy);
    if (lie_core_generation_policy_snapshot(s->worker, &sampling_policy, NULL) == LIE_OK) {
      json_object *defaults = json_object_new_object();
      json_object_object_add(defaults, "temperature", json_object_new_double(sampling_policy.temperature));
      json_object_object_add(defaults, "top_k", json_object_new_int(sampling_policy.top_k));
      json_object_object_add(defaults, "top_p", json_object_new_double(sampling_policy.top_p));
      json_object_object_add(b, "sampling_defaults", defaults);
    }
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
    json_object_object_add(o,"budget_mode",json_object_new_string(
        i->requested_bytes==LIE_CACHE_RAM_AUTO?"auto":i->requested_bytes?"explicit":"off"));
    json_object_object_add(o,"budget_status",json_object_new_string(lie_cache_ram_status_name(i->budget_status)));
    json_object_object_add(o,"requested_bytes",i->requested_bytes==LIE_CACHE_RAM_AUTO?
        NULL:json_object_new_uint64(i->requested_bytes));
    json_object_object_add(o,"desired_bytes",json_object_new_uint64(i->desired_bytes));
    json_object_object_add(o,"largest_state_bytes",json_object_new_uint64(i->largest_state_bytes));
    json_object_object_add(o,"observed_tokens",json_object_new_uint64(i->observed_tokens));
    json_object_object_add(o,"context_tokens",json_object_new_uint64(i->context_tokens));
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
    (void)lie_gauge_set(s->metrics,s->telemetry->preparation_scope,
                        info->prefill.scope==LIE_TIMING_PREPARED_PHASES);
    (void)lie_gauge_set(s->metrics,s->telemetry->preparation_active,
                        info->prefill.active);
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
            if(p->scope==LIE_TIMING_PREPARED_PHASES)
                printf(" | preparation + prefill interval union | active %u; avg since core creation\n",p->active);
            else puts(" | executor time; avg since core creation");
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
    lie_http_telemetry_detail_update(s,force);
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
        lie_schedule_info schedule;
        lie_schedule_info_init(&schedule);
        if (lie_core_schedule_snapshot(s->worker, &schedule, NULL) == LIE_OK) {
            const char *policy = schedule.mode == LIE_SCHEDULE_COLD_EXCLUSIVE
                ? "cold-exclusive" : schedule.mode == LIE_SCHEDULE_SWEEP ? "sweep" : "fair";
            json_object_object_add(scheduler,"policy",json_object_new_string(policy));
        }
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
        json_object_object_add(j,"throughput",lie_http_throughput_json(&throughput));
    }else json_object_object_add(j,"throughput",NULL);
    lie_http_telemetry_detail_json(s,j);
    const char *unknown[]={"memory","speculation","latency"};
    for (size_t i=0;i<sizeof(unknown)/sizeof(*unknown);++i) json_object_object_add(j,unknown[i],NULL);
    return lie_http_json_text(j);
}
