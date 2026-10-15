/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "core_clock.h"
#include "core_input.h"
#include "generation.h"
#include "lie/core.h"
#include "lie/inference.h"
#include "lie/tool_format.h"
#include "prefix_cache.h"
#include "scheduler.h"
#include "throughput.h"
#include "diagnostics.h"
#include "work_clock.h"
#include "lie/preparation.h"
_Static_assert(LIE_CORE_JOBS==LIE_SCHEDULER_ROWS,"scheduler row capacity must match the core");
_Static_assert(LIE_CORE_JOBS<=LIE_WORK_CLOCK_SLOTS,"preparation clock must fit all admitted jobs");
#include "lie/reasoning.h"
#include <errno.h>
#include <math.h>
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <unistd.h>

bool lie_worker_clock_ns(uint64_t *);
void lie_worker_trace_job_locked(lie_core *,lie_job *,lie_trace_kind,lie_status,
                              uint32_t,uint32_t,uint64_t,bool);
bool lie_worker_clock_ns(uint64_t *out) {
    return lie_core_monotonic_ns(out);
}
void lie_worker_trace_job_locked(lie_core *w,lie_job *j,lie_trace_kind kind,
                              lie_status status,uint32_t position,uint32_t tokens,
                              uint64_t duration,bool valid) {
    if(!w->scheduler.info.trace_enabled)return;
    lie_schedule_event event;lie_schedule_event_init(&event);
    event.kind=kind;event.status=status;event.rows=1;
    event.clock_valid=lie_worker_clock_ns(&event.timestamp_ns)&&valid;
    event.duration_ns=duration;event.jobs[0]=j->trace_id;
    event.positions[0]=position;event.tokens[0]=tokens;event.outcomes[0]=status;
    lie_scheduler_record(&w->scheduler,&event);
}
void lie_worker_signal_fd(int fd) {
    uint64_t one=1; ssize_t n;
    do { n=write(fd,&one,sizeof(one)); } while (n<0 && errno==EINTR);
    if (n!=(ssize_t)sizeof(one) && !(n<0 && errno==EAGAIN)) abort();
}
void lie_worker_publish_attention_dispatch(lie_core *w) {
    lie_attention_dispatch_info info;lie_attention_dispatch_info_init(&info);
    lie_error error={0};
    if(lie_model_attention_dispatch_snapshot(w->model,&info,&error)!=LIE_OK)
        lie_attention_dispatch_info_init(&info); /* Explicitly unavailable, never inferred zero work. */
    pthread_mutex_lock(&w->gate);w->attention_dispatch=info;pthread_mutex_unlock(&w->gate);
}
void lie_worker_poison(lie_core *w, const lie_error *error) {
    pthread_mutex_lock(&w->gate);
    w->info.state=LIE_FAILED;
    snprintf(w->info.error,sizeof(w->info.error),"%s",error->message);
    pthread_mutex_unlock(&w->gate); lie_worker_signal_fd(w->notice);
}
static void *work(void *arg) {
    lie_core *w=arg; lie_error error={0};
    lie_core_model_admit(w,&error);
    for (;;) {
        pthread_mutex_lock(&w->gate);
        bool profile=w->diagnostics.enabled;
        uint64_t profile_revision=w->diagnostics_revision;
        lie_host_cpu_probe host;
        lie_host_cpu_begin(&host,profile);
        uint64_t turn_start=0,service_before=0;
        bool turn_clock=profile&&lie_worker_clock_ns(&turn_start);
        if(profile)service_before=lie_diagnostics_service(&w->diagnostics);
        lie_schedule_mode mode=w->scheduler.info.mode;
        lie_scheduler_count(&w->scheduler,&w->scheduler.info.turns);
        pthread_mutex_unlock(&w->gate);
        uint64_t cpu_started=lie_host_cpu_mark(&host);
        bool progress=false;
        /* Every admitted ticket or hint increments this count; progress
         * replaces it with the provider's authoritative retained-I/O count.
         * With zero retained work there is nothing to drain or poll. */
        if (w->preparation_progress_needed)
            lie_core_preparation_collect(w);
        lie_host_cpu_add(&host,cpu_started,&host.prepare_ns);
        cpu_started=lie_host_cpu_mark(&host);
        progress=lie_core_ssd_collect(w); size_t present=0;
        lie_host_cpu_add(&host,cpu_started,&host.store_ns);
        lie_core_schedule_owner_turn(w,mode,&host,&progress,&present);
        lie_store_info store;
        cpu_started=lie_host_cpu_mark(&host);
        lie_store_snapshot(w->store,&store);
        lie_host_cpu_add(&host,cpu_started,&host.snapshot_ns);
        pthread_mutex_lock(&w->gate);w->info.ssd=store;w->info.cache=w->cache.info;pthread_mutex_unlock(&w->gate);
        if(profile){
            uint64_t end=0;bool valid=lie_worker_clock_ns(&end)&&turn_clock&&end>=turn_start;
            pthread_mutex_lock(&w->gate);
            if(w->diagnostics.enabled&&profile_revision==w->diagnostics_revision){
                lie_diagnostics_turn(&w->diagnostics,valid?end-turn_start:0,service_before,valid);
                lie_host_cpu_finish(&w->diagnostics,&host);
            }
            pthread_mutex_unlock(&w->gate);
        }
        if (atomic_load(&w->stop) && !present && !store.pending &&
            !w->preparation_outstanding) break;
        if (progress) continue;
        if (lie_core_owner_wait(w,profile,profile_revision))
            w->preparation_progress_needed=true;
    }
    /* Idle GPU slots have the same owner and must retire before the model. */
    lie_error resident_error={0};
    if(lie_core_resident_close(w,&resident_error)!=LIE_OK)
        lie_worker_poison(w,&resident_error);
    /* Drain the bounded independent writer before reporting STOPPED. */
    lie_store_close(&w->store);
    lie_prefix_cache_clear(&w->cache);
    lie_status closed=w->model?lie_model_close(&w->model,&error):LIE_OK;
    pthread_mutex_lock(&w->gate);
    w->info.cache=w->cache.info;
    if(closed!=LIE_OK){
        const char *message=error.message[0]?error.message:"model_close_failed";
        size_t used=strlen(w->info.error);
        snprintf(w->info.error+used,sizeof(w->info.error)-used,
                 used?"; model close: %s":"%s",message);
    }
    w->info.state=LIE_STOPPED;
    pthread_mutex_unlock(&w->gate);
    lie_worker_signal_fd(w->notice); return NULL;
}
lie_core *lie_core_create_prefill(const lie_core_options *o,const lie_prefill_options *prefill,
                                  const lie_steering_model_options *steering) {
    if(lie_core_options_check(o,prefill,false)!=LIE_CORE_OPTIONS_OK)return NULL;
    const uint32_t capacity=prefill&&prefill->capacity_tokens?prefill->capacity_tokens:o->chunk;
    /* Prefix support is model-specific and checked after capability admission.
     * A provider without predictor state may run only with caches disabled. */
    if(steering&&(!LIE_DIRECTIONAL_STEERING||steering->abi_version!=LIE_STEERING_MODEL_ABI||
       steering->struct_bytes!=sizeof(*steering)||!steering->file||!*steering->file||!steering->vector_budget_bytes||
       steering->defaults.abi_version!=LIE_STEERING_POLICY_ABI||steering->defaults.struct_bytes!=sizeof(steering->defaults)||
       !isfinite(steering->defaults.ffn)||fabsf(steering->defaults.ffn)>100||
       !isfinite(steering->defaults.attention)||fabsf(steering->defaults.attention)>100))return NULL;
    lie_core *w=calloc(1,sizeof(*w)); if (!w) return NULL;
    lie_generation_policy_init(&w->generation_policy);
    lie_scheduler_init(&w->scheduler);
    lie_throughput_info_init(&w->throughput);
    lie_preparation_info_init(&w->preparation_info);
    lie_diagnostics_info_init(&w->diagnostics);
    lie_loop_info_init(&w->loops);
    lie_completion_info_init(&w->completions);
    lie_attention_dispatch_info_init(&w->attention_dispatch);
    lie_kernel_plan_info_init(&w->kernel_plan);
    w->info.rope_profile=o->rope_profile;
    w->wake=w->notice=-1; w->options=*o; w->path=strdup(o->model_path);
    w->options.model_path=w->path;
    lie_prefill_info_init(&w->prefill);w->prefill.capacity_tokens=capacity;
    w->prefill.chunk_tokens=o->chunk;w->prefill.revision=1;
    unsigned char output_nonce[16];
    if(RAND_bytes(output_nonce,sizeof(output_nonce))!=1)goto fail;
    for(unsigned k=0;k<sizeof(output_nonce);++k)
        snprintf(w->output_namespace+2*k,3,"%02x",output_nonce[k]);
    if(o->mtp_model_path){w->mtp_path=strdup(o->mtp_model_path);if(!w->mtp_path)goto fail;w->options.mtp_model_path=w->mtp_path;}
    if(o->vision_model_path){w->vision_path=strdup(o->vision_model_path);if(!w->vision_path)goto fail;w->options.vision_model_path=w->vision_path;}
    if(steering){w->steering_path=strdup(steering->file);if(!w->steering_path)goto fail;
        w->steering_options=*steering;w->steering_options.file=w->steering_path;}
    if(o->ssd.directory){
        w->ssd_path=strdup(o->ssd.directory);w->options.ssd.directory=w->ssd_path;
        if(!w->ssd_path)goto fail;
    }
    lie_prefix_cache_init(&w->cache,o->prefix_cache_bytes);w->info.cache=w->cache.info;w->info.cache_policy=o->cache_policy;
    atomic_init(&w->stop,false);
    if (!w->path) goto fail;
    w->wake=eventfd(0,EFD_NONBLOCK|EFD_CLOEXEC); w->notice=eventfd(0,EFD_NONBLOCK|EFD_CLOEXEC);
    if (w->wake<0 || w->notice<0) goto fail;
    if (pthread_mutex_init(&w->gate,NULL)) goto fail;
    if (pthread_create(&w->thread,NULL,work,w)) { pthread_mutex_destroy(&w->gate); goto fail; }
    return w;
fail:
    if (w->wake>=0) close(w->wake);
    if (w->notice>=0) close(w->notice);
    free(w->steering_path);free(w->vision_path);free(w->mtp_path);free(w->ssd_path);free(w->path); free(w); return NULL;
}
lie_core *lie_core_create_steered(const lie_core_options *o,const lie_steering_model_options *s){
    return lie_core_create_prefill(o,NULL,s);
}
lie_core *lie_core_create(const lie_core_options *o){return lie_core_create_prefill(o,NULL,NULL);}
void lie_core_stop(lie_core *w) {
    atomic_store(&w->stop,true);
    pthread_mutex_lock(&w->gate);
    if (w->info.state!=LIE_STOPPED) w->info.state=LIE_STOPPING;
    pthread_mutex_unlock(&w->gate); lie_worker_signal_fd(w->wake);
}
void lie_core_destroy(lie_core *w) {
    lie_core_info info; lie_core_snapshot(w,&info); if (info.state!=LIE_STOPPED) abort();
    pthread_join(w->thread,NULL); close(w->wake); close(w->notice);
    pthread_mutex_destroy(&w->gate);free(w->steering_path);free(w->vision_path);free(w->mtp_path);free(w->ssd_path); free(w->path); free(w);
}
int lie_core_fd(lie_core *w) { return w->notice; }
