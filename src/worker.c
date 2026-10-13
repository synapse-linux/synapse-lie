/* SPDX-License-Identifier: MIT */
#include "core_events.h"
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
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <time.h>
#include <unistd.h>

struct lie_job {
  lie_core *owner;
  lie_core_request request;
  void *request_storage;
  size_t request_bytes;
  bool automatic_output;
  unsigned output_limit; /* Worker-owned; input reservation remains immutable. */
  int32_t *output_ids;
  lie_token_logprobs *scores;
  size_t *score_offsets, visible_bytes, scored_bytes;
  float *reporting_logits;
  lie_stop_state stop;
  lie_reasoning_decoder reasoning;
  lie_reasoning_format reasoning_format; /* Immutable admission copy. */
  bool thinking_started;
  lie_job_completion_info completion; /* Job gate; final physical observation. */
  lie_loop_options loop_options;
  lie_loop_detector *loop_detector;
  lie_loop_report loop_report; /* Job gate; accepted physical output only. */
  int32_t reasoning_close[LIE_REASONING_CLOSE_MAX];
  size_t reasoning_close_count, reasoning_close_offset;
  bool forcing_reasoning, has_answer, answer_non_whitespace, reasoning_budget_inherited;
  lie_flow *flow;
  lie_event_stream *events;
  unsigned
      output_mode; /* Single consumer: 0 unset, 1 legacy raw, 2 semantic. */
  char output_identity[64];
  atomic_uint refs;
  atomic_bool cancel;
  atomic_bool semantic_active, semantic_done;
  /* Metadata synchronized separately from the model; never holds GPU work. */
  pthread_mutex_t gate;
  lie_job_info info;
  lie_prefill_info prefill; /* Immutable job admission configuration. */
  lie_sequence *sequence; /* worker only */
  uint64_t preparation_ticket;
  size_t preparation_count;
  lie_work_ticket preparation_clock;
  bool preparation_timed;
  unsigned char cache_scope[32];
  unsigned char semantic_scope[32]; /* Image/chunk identity before steering composition. */
  lie_job_steering_info steering; /* Copied requests/snapshots under job gate. */
  lie_steering_schedule_info *schedule; /* Optional copied immutable steps. */
  int32_t *prompt;
  size_t tokens, fed;
  size_t checkpoint, next_continued, last_capture;
  char *rendered;
  size_t rendered_bytes, rendered_capacity;
  size_t *text_offsets;
  bool text_lookup, text_complete, shutdown_saved, finish_pending;
  lie_cache_reason capture_pending;
  lie_cache_metadata restored_metadata;
  bool cache_checked, capture_checked;
  bool ssd_checked;
  uint64_t ssd_ticket;
  uint32_t position;   /* Last validated completed frontier; worker only. */
  uint64_t trace_id;   /* Immutable admission identity, independent of slot reuse. */
  bool executing;      /* Protected by owner gate; cancellation observation. */
  bool output_blocked; /* Worker-owned, aggregate snapshot under owner gate. */
  uint64_t diagnostic_decode_end, diagnostic_service_end, diagnostic_blocked;
};
struct lie_core {
  pthread_t thread;
  pthread_mutex_t gate;
  atomic_bool stop;
  lie_core_info info;
  lie_attention_dispatch_info attention_dispatch;
  lie_core_options options;
  lie_generation_policy generation_policy;
  lie_reasoning_format reasoning_format; /* Published with READY. */
  lie_loop_info loops; /* Core gate; shared authoritative observations. */
  lie_completion_info completions; /* Core gate; one latest record, all counts. */
  lie_prefill_info prefill; /* Configuration protected by the core gate. */
  char *path;
  char output_namespace[33]; /* Independent of HTTP; unique across core
                                restarts. */
  char *mtp_path, *vision_path;
  char *steering_path;
  lie_steering_model_options steering_options;
  lie_steering_model_info steering_info; /* Immutable READY admission record. */
  lie_job *jobs[LIE_CORE_JOBS];
  unsigned preparing; /* Bounded admission copies, protected by gate. */
  int wake, notice;
  lie_model *model;
  lie_prefix_cache cache;
  lie_store *store;
  char *ssd_path;
  lie_job *dispatch; /* Pinned worker job, protected by owner gate. */
  lie_scheduler scheduler; /* State/trace protected by the core gate. */
  lie_throughput_info throughput; /* Canonical scoped timing; core gate. */
  lie_diagnostics_info diagnostics; /* Optional, core gate; no extra owner. */
  uint64_t diagnostics_revision;
  lie_preparation_api preparation; /* Owner-only immutable capability. */
  lie_preparation_info preparation_info; /* Owner-published under core gate. */
  uint32_t preparation_outstanding;
  lie_work_clock prefill_clock; /* Owner only; public counters use the gate. */
  lie_work_clock_info prefill_published;
};
static bool clock_ns(uint64_t *);
static void poison(lie_core *, const lie_error *);
static atomic_uint_fast64_t preparation_domain=1;
static bool preparation_clock_init(lie_work_clock *clock) {
    uint_fast64_t domain=atomic_load(&preparation_domain);
    while (domain && domain<UINT64_MAX) {
        if (atomic_compare_exchange_weak(&preparation_domain,&domain,domain+1))
            return lie_work_clock_init(clock,domain);
    }
    return false;
}

static void preparation_end(lie_job *j, lie_status status, uint64_t units,
                             uint64_t now, bool valid) {
    if (!j->preparation_timed) return;
    lie_core *w=j->owner;
    lie_work_elapsed elapsed;
    lie_work_outcome outcome=status==LIE_OK?LIE_WORK_COMPLETE:
        status==LIE_CANCELLED?LIE_WORK_CANCELLED:LIE_WORK_FAILED;
    if (!lie_work_clock_end(&w->prefill_clock,j->preparation_clock,now,valid,
                            outcome,units,&elapsed)) abort();
    j->preparation_timed=false;
    pthread_mutex_lock(&j->gate);
    j->info.prefill_timing_scope=LIE_TIMING_PREPARED_PHASES;
    if (!elapsed.valid || elapsed.elapsed_ns>UINT64_MAX-j->info.prefill_ns)
        j->info.timing_valid=false;
    else j->info.prefill_ns+=elapsed.elapsed_ns;
    pthread_mutex_unlock(&j->gate);
    pthread_mutex_lock(&w->gate);
    const lie_work_clock_info *i=&w->prefill_clock.info;
    w->throughput.prefill.active=i->active;
    /* Only publish whole overlapping cohorts. Neither a sum of request
     * timers nor partial time with fully credited tokens is a valid rate. */
    if (!i->active) {
        const lie_work_clock_info *old=&w->prefill_published;
        lie_throughput_record_many(&w->throughput.prefill,i->completed-old->completed,
            i->units-old->units,i->union_ns-old->union_ns,i->valid,
            i->failed-old->failed+i->cancelled-old->cancelled);
        w->prefill_published=*i;
    }
    pthread_mutex_unlock(&w->gate);
}
static lie_status preparation_release(lie_job *j, lie_status status, lie_error *error) {
    if (!j->preparation_ticket) return LIE_OK;
    if (j->preparation_timed) {
        uint64_t now=0;bool valid=clock_ns(&now);
        preparation_end(j,status,0,now,valid);
    }
    lie_core *w=j->owner;
    lie_status rc=w->preparation.release(w->model,j->preparation_ticket,error);
    j->preparation_ticket=0;
    j->preparation_count=0;
    return rc;
}
static void trace_job_locked(lie_core *,lie_job *,lie_trace_kind,lie_status,
                              uint32_t,uint32_t,uint64_t,bool);
static void set_output_blocked(lie_core *w, lie_job *j, bool value) {
    if (j->output_blocked==value) return;
    j->output_blocked=value;
    pthread_mutex_lock(&w->gate);
    if (value) ++w->info.output_blocked;
    else --w->info.output_blocked;
    if (w->diagnostics.enabled) {
        uint64_t now=0; bool valid=clock_ns(&now);
        if (!valid) w->diagnostics.valid=false;
        if (value) j->diagnostic_blocked=valid?now:0;
        else if (j->diagnostic_blocked) {
            if (!valid || now<j->diagnostic_blocked) w->diagnostics.valid=false;
            else {
                lie_diagnostics_add(&w->diagnostics,&w->diagnostics.blocked_intervals,1);
                lie_diagnostics_add(&w->diagnostics,&w->diagnostics.blocked_ns,now-j->diagnostic_blocked);
            }
            j->diagnostic_blocked=0;
        }
    }
    trace_job_locked(w,j,value?LIE_TRACE_OUTPUT_BLOCKED:LIE_TRACE_OUTPUT_RESUMED,
                       LIE_OK,j->position,0,0,true);
    pthread_mutex_unlock(&w->gate);
}
static void begin_call(lie_core *w, lie_job *j, bool prefill) {
    pthread_mutex_lock(&w->gate);
    if (w->dispatch) abort();
    w->dispatch=j; j->executing=true;
    w->info.executor_phase=prefill?LIE_EXECUTOR_PREFILL:LIE_EXECUTOR_DECODE;
    if (prefill) ++w->info.prefill_started;
    else ++w->info.decode_started;
    pthread_mutex_unlock(&w->gate);
}
static bool clock_ns(uint64_t *out) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t) || t.tv_sec<0 || t.tv_nsec<0 ||
        t.tv_nsec>=1000000000 || (uint64_t)t.tv_sec>(UINT64_MAX-(uint64_t)t.tv_nsec)/1000000000)
        return false;
    *out=(uint64_t)t.tv_sec*1000000000+(uint64_t)t.tv_nsec; return true;
}
static void trace_job_locked(lie_core *w,lie_job *j,lie_trace_kind kind,
                              lie_status status,uint32_t position,uint32_t tokens,
                              uint64_t duration,bool valid) {
    if(!w->scheduler.info.trace_enabled)return;
    lie_schedule_event event;lie_schedule_event_init(&event);
    event.kind=kind;event.status=status;event.rows=1;
    event.clock_valid=clock_ns(&event.timestamp_ns)&&valid;
    event.duration_ns=duration;event.jobs[0]=j->trace_id;
    event.positions[0]=position;event.tokens[0]=tokens;event.outcomes[0]=status;
    lie_scheduler_record(&w->scheduler,&event);
}
static void trace_batch_locked(lie_core *w,const lie_inference_row *rows,
                                const size_t *indices,size_t n,lie_trace_kind kind,
                                lie_status status,uint64_t duration,bool valid) {
    if(!w->scheduler.info.trace_enabled)return;
    lie_schedule_event event;lie_schedule_event_init(&event);
    event.kind=kind;event.status=status;event.duration_ns=duration;
    event.clock_valid=clock_ns(&event.timestamp_ns)&&valid;
    for(size_t i=0;i<n;++i)if(rows[i].selected){
        unsigned k=event.rows++;event.jobs[k]=w->jobs[indices[i]]->trace_id;
        bool completed=kind==LIE_TRACE_DECODE_END;
        event.outcomes[k]=completed?(status==LIE_OK?rows[i].outcome.status:status):LIE_OK;
        bool confirmed=completed&&status==LIE_OK&&rows[i].outcome.status==LIE_OK;
        event.positions[k]=confirmed?
            rows[i].outcome.result.position:rows[i].position;
        event.tokens[k]=completed?(confirmed?
            rows[i].outcome.result.emitted:0):(uint32_t)rows[i].reservation.tokens;
    }
    lie_scheduler_record(&w->scheduler,&event);
}
static void record_call(lie_job *j, bool prefill, bool started_ok, uint64_t started,
                        unsigned requested_input,unsigned completed_input,lie_status status) {
    /* Read before taking the metadata gate: gate, token rendering, flow credit
     * stalls and other sessions are not part of these executor-call durations. */
    uint64_t ended=0; bool ended_ok=clock_ns(&ended);
    bool prepared=prefill&&j->preparation_ticket;
    if (prepared) preparation_end(j,status,completed_input,ended,ended_ok);
    pthread_mutex_lock(&j->gate);
    uint64_t *total=prefill?&j->info.prefill_ns:&j->info.decode_ns;
    if (!prepared && (!started_ok || !ended_ok || ended<started || ended-started>UINT64_MAX-*total))
        j->info.timing_valid=false;
    else if (!prepared) *total+=ended-started;
    if (prefill) { ++j->info.prefill_calls; j->info.prefill_tokens+=completed_input; }
    else ++j->info.decode_calls;
    pthread_mutex_unlock(&j->gate);
    lie_core *w=j->owner;
    pthread_mutex_lock(&w->gate);
    if (w->dispatch!=j) abort();
    if (prefill) ++w->info.prefill_returned;
    else ++w->info.decode_returned;
    if (!prepared) lie_throughput_record(prefill?&w->throughput.prefill:&w->throughput.decode,
                          completed_input,
                          started_ok&&ended_ok&&ended>=started?ended-started:0,
                          started_ok&&ended_ok&&ended>=started,status!=LIE_OK);
    if (w->diagnostics.enabled && prefill) {
        lie_diagnostics_info *d=&w->diagnostics;
        bool valid=started_ok&&ended_ok&&ended>=started;
        uint64_t duration=valid?ended-started:0;
        /* Completed_input is authoritative on success; failed calls retain
         * duration with zero accepted tokens in their intended size bucket. */
        unsigned count=requested_input;
        unsigned bucket=count<=32?0:count<=128?1:count<=512?2:3;
        lie_throughput_record(&d->prefill,completed_input,duration,valid,status!=LIE_OK);
        lie_throughput_record(&d->prefill_sizes[bucket],completed_input,duration,valid,status!=LIE_OK);
        lie_throughput_record(&d->prefill_shapes[count==j->prefill.chunk_tokens?0:1],
                             completed_input,duration,valid,status!=LIE_OK);
        d->last_prefill_job=j->trace_id;
        d->last_prefill_tokens=count;d->last_prefill_context=(uint32_t)j->fed;
        d->last_prefill_cached=j->info.cached_tokens;d->last_prefill_chunk=j->prefill.chunk_tokens;
        if(!valid)d->valid=false;
    }
    trace_job_locked(w,j,prefill?LIE_TRACE_PREFILL_END:LIE_TRACE_DECODE_END,status,
                      j->position+completed_input,completed_input,
                      started_ok&&ended_ok&&ended>=started?ended-started:0,
                      started_ok&&ended_ok&&ended>=started);
    w->dispatch=NULL; j->executing=false; w->info.executor_phase=LIE_EXECUTOR_IDLE;
    pthread_mutex_unlock(&w->gate);
}
static void signal_fd(int fd) {
    uint64_t one=1; ssize_t n;
    do { n=write(fd,&one,sizeof(one)); } while (n<0 && errno==EINTR);
    if (n!=(ssize_t)sizeof(one) && !(n<0 && errno==EAGAIN)) abort();
}
static void drain_fd(int fd) {
    uint64_t value; ssize_t n;
    do { n=read(fd,&value,sizeof(value)); } while (n<0 && errno==EINTR);
    if (n!=(ssize_t)sizeof(value) && !(n<0 && errno==EAGAIN)) abort();
}
static void job_drop(lie_job *j) {
  if (atomic_fetch_sub(&j->refs, 1) != 1)
    return;
  lie_event_stream_destroy(j->events);
  lie_loop_detector_destroy(j->loop_detector);
  if (lie_flow_destroy(&j->flow) != LIE_FLOW_OK)
    abort();
  free(j->request_storage);
  free(j->output_ids);
  free(j->scores);
  free(j->score_offsets);
  free(j->reporting_logits);
  free(j->schedule);
  free(j->prompt);
  free(j->rendered);
  free(j->text_offsets);
  lie_cache_metadata_clear(&j->restored_metadata);
  pthread_mutex_destroy(&j->gate);
  free(j);
}
void lie_job_snapshot(lie_job *j, lie_job_info *out) {
    pthread_mutex_lock(&j->gate); *out=j->info; pthread_mutex_unlock(&j->gate);
}
lie_status lie_job_steering_snapshot(lie_job *j,lie_job_steering_info *out,lie_error *e){
    if(!j||!out||out->abi_version!=LIE_JOB_STEERING_ABI||out->struct_bytes!=sizeof(*out)){
        if(e)snprintf(e->message,sizeof(e->message),"invalid job steering snapshot");
        return LIE_INVALID;
    }
    pthread_mutex_lock(&j->gate);*out=j->steering;pthread_mutex_unlock(&j->gate);return LIE_OK;
}
static bool steering_settings_valid(const lie_steering_settings *s){
    return s&&s->abi_version==LIE_STEERING_POLICY_ABI&&s->struct_bytes==sizeof(*s)&&
           isfinite(s->ffn)&&fabsf(s->ffn)<=100&&isfinite(s->attention)&&fabsf(s->attention)<=100;
}
lie_status lie_job_steering_schedule_snapshot(lie_job *j,lie_steering_schedule_info *out,lie_error *e){
    if(!j||!out||out->abi_version!=LIE_STEERING_SCHEDULE_ABI||out->struct_bytes!=sizeof(*out)){
        if(e)snprintf(e->message,sizeof(e->message),"invalid steering schedule snapshot");
        return LIE_INVALID;
    }
    pthread_mutex_lock(&j->gate);
    if(j->schedule)*out=*j->schedule;
    else *out=(lie_steering_schedule_info){.abi_version=LIE_STEERING_SCHEDULE_ABI,.struct_bytes=sizeof(*out),.terminal=j->info.retired};
    pthread_mutex_unlock(&j->gate);return LIE_OK;
}
lie_status lie_job_change_steering(lie_job *j,const lie_steering_settings *settings,uint64_t *ticket,lie_error *e){
    if(!j||!ticket||!steering_settings_valid(settings)){
        if(e)snprintf(e->message,sizeof(e->message),"invalid job steering scales");
        return LIE_INVALID;
    }
    lie_core *w=j->owner;lie_status rc=LIE_OK;
    pthread_mutex_lock(&j->gate);
    if(!w->steering_path)rc=LIE_UNSUPPORTED;
    else if(j->info.retired||j->info.finish!=LIE_FINISH_NONE||atomic_load(&j->cancel)||atomic_load(&w->stop))rc=LIE_CANCELLED;
    else if(j->schedule)rc=LIE_INVALID;
    else if(j->steering.pending||j->steering.submitted==UINT64_MAX)rc=LIE_RESOURCE_LIMIT;
    if(rc==LIE_OK){
        j->steering.requested=*settings;
        if(j->steering.requested.ffn==0)j->steering.requested.ffn=0;
        if(j->steering.requested.attention==0)j->steering.requested.attention=0;
        j->steering.pending=true;*ticket=++j->steering.submitted;
    }
    pthread_mutex_unlock(&j->gate);
    if(rc==LIE_OK)signal_fd(w->wake);
    else if(e)snprintf(e->message,sizeof(e->message),"job steering change refused (%d)",rc);
    return rc;
}
/* Existing inference owner only. Never compose a new policy with an already
 * composed scope. Refresh after every retained call, even when the boundary
 * settings repeat: the first call under a changed scale adds a history epoch. */
static lie_status steering_refresh(lie_job *j,lie_error *e){
    if(!j->owner->steering_path)return LIE_OK;
    lie_steering_policy_info policy={.abi_version=LIE_STEERING_POLICY_ABI,.struct_bytes=sizeof(policy)};
    unsigned char combined[32];lie_status rc=lie_sequence_steering_info(j->sequence,&policy,e);
    if(rc==LIE_OK&&policy.completed_positions!=j->position){
        rc=LIE_BACKEND_FAILED;if(e)snprintf(e->message,sizeof(e->message),"job and steering retained frontiers diverged");
    }
    if(rc==LIE_OK)rc=lie_sequence_steering_cache_scope(j->sequence,j->semantic_scope,combined,e);
    if(rc==LIE_OK){
        memcpy(j->cache_scope,combined,32);
        pthread_mutex_lock(&j->gate);j->steering.policy_ready=true;j->steering.policy=policy;
        memcpy(j->steering.semantic_scope,j->semantic_scope,32);memcpy(j->steering.combined_scope,combined,32);
        pthread_mutex_unlock(&j->gate);
    }
    return rc;
}
void lie_job_retain(lie_job *j) {
  if (j)
    atomic_fetch_add(&j->refs, 1);
}
unsigned lie_job_output_capacity(lie_job *j) {
  return j ? j->request.max_tokens : 0;
}
size_t lie_job_retention_bytes(lie_job *j) {
  if (!j)
    return 0;
  lie_core_info info;
  lie_core_snapshot(j->owner, &info);
  size_t n = sizeof(*j) + j->request_bytes +
             (size_t)info.model.context_tokens * sizeof(int32_t) +
             j->request.max_tokens * sizeof(int32_t);
  if(j->schedule)n+=sizeof(*j->schedule);
  if (j->request.generation.logprobs)
    n += j->request.max_tokens * (sizeof(lie_token_logprobs) + sizeof(size_t));
  n += (size_t)j->request.max_tokens * LIE_CORE_TOKEN_BYTES * 12;
  n += LIE_OUTPUT_SLOTS *
           (LIE_MTP_MAX_OUTPUT * LIE_CORE_TOKEN_BYTES + LIE_STOP_BYTES) +
       4096;
  return n;
}
static void score_copy(lie_job *j, size_t index, lie_token_logprobs *out) {
  *out = j->scores[index];
  if (j->request.stop_count) {
    size_t start = j->score_offsets[index];
    size_t visible = j->visible_bytes > start ? j->visible_bytes - start : 0;
    if (out->token.bytes > visible)
      out->token.bytes = visible;
  }
}
lie_status lie_job_logprob(lie_job *j, size_t index, lie_token_logprobs *out) {
  if (!j || !out)
    return LIE_INVALID;
  pthread_mutex_lock(&j->gate);
  lie_status rc = !j->scores                       ? LIE_UNSUPPORTED
                  : index >= j->info.output_tokens ? LIE_INVALID
                                                   : LIE_OK;
  if (rc == LIE_OK)
    score_copy(j, index, out);
  pthread_mutex_unlock(&j->gate);
  return rc;
}
lie_status lie_job_logprobs(lie_job *j, size_t offset, lie_token_logprobs *out,
                            size_t capacity, size_t *required) {
  if (!j || !required || (!out && capacity))
    return LIE_INVALID;
  pthread_mutex_lock(&j->gate);
  lie_status rc = !j->scores                       ? LIE_UNSUPPORTED
                  : offset > j->info.output_tokens ? LIE_INVALID
                                                   : LIE_OK;
  *required = rc == LIE_OK ? j->info.output_tokens - offset : 0;
  if (rc == LIE_OK && *required > capacity)
    rc = LIE_BUFFER_SMALL;
  if (rc == LIE_OK && *required)
    for (size_t i = 0; i < *required; ++i)
      score_copy(j, offset + i, out + i);
  pthread_mutex_unlock(&j->gate);
  return rc;
}
bool lie_job_cache_metadata(lie_job *j,lie_cache_metadata *out){
    if(!j||!out)return false;
    pthread_mutex_lock(&j->gate);bool ok=lie_cache_metadata_copy(out,&j->restored_metadata);pthread_mutex_unlock(&j->gate);return ok;
}
static bool append_text(lie_job *j,const char *text,size_t n){
    if(n>LIE_CACHE_TEXT_MAX-j->rendered_bytes)return false;
    size_t want=j->rendered_bytes+n+1;
    if(want>j->rendered_capacity){size_t cap=j->rendered_capacity?j->rendered_capacity:4096;
        while(cap<want)cap*=2;
        if(cap>LIE_CACHE_TEXT_MAX+1)cap=LIE_CACHE_TEXT_MAX+1;
        char *p=realloc(j->rendered,cap);if(!p)return false;j->rendered=p;j->rendered_capacity=cap;}
    if(n)memcpy(j->rendered+j->rendered_bytes,text,n);
    j->rendered_bytes+=n;j->rendered[j->rendered_bytes]=0;return true;
}
static bool render_prompt(lie_core *w,lie_job *j){
    j->text_offsets=calloc((size_t)w->options.context+1,sizeof(*j->text_offsets));
    if(!j->text_offsets)return false;
    for(size_t k=0;k<j->tokens;++k){char piece[LIE_CORE_TOKEN_BYTES];size_t n=0;lie_error e={0};
        lie_status rc=lie_model_token_text(w->model,j->prompt[k],piece,sizeof(piece),&n,&e);
        if(rc!=LIE_OK||n>sizeof(piece)||!append_text(j,piece,n)){
            free(j->text_offsets);j->text_offsets=NULL;
            free(j->rendered);j->rendered=NULL;j->rendered_bytes=j->rendered_capacity=0;return false;}
        j->text_offsets[k+1]=j->rendered_bytes;
    }
    return true;
}
/* Core policies choose a live capture frontier, never rewind recurrent state.
 */
static void checkpoint_targets(lie_core *w,lie_job *j){
    const lie_cache_policy *p=&w->options.cache_policy;
    if(!w->options.prefix_cache_bytes&&!w->store){j->checkpoint=j->next_continued=0;return;}
    if(!p->enabled){j->checkpoint=j->tokens>=j->prefill.chunk_tokens?j->tokens-j->tokens%j->prefill.chunk_tokens:j->tokens;return;}
    uint32_t n=(uint32_t)j->tokens;
    if(p->cold_max_tokens&&n>p->cold_max_tokens)n=p->cold_max_tokens;
    if(j->request.kind==LIE_INPUT_MESSAGES){size_t anchor=0;lie_error error={0};
        if(lie_model_chat_anchor(w->model,j->prompt,j->tokens,&anchor,&error)==LIE_OK&&anchor>=p->min_tokens&&anchor<n)n=(uint32_t)anchor;
    }
    n=lie_cache_store_len(p,n);
    j->checkpoint=n>=p->min_tokens?n:0;
    uint32_t interval=lie_cache_continued_step(p);
    j->next_continued=interval?((j->position/interval)+1)*(size_t)interval:0;
}
static const char *lookup_text(lie_job *j,size_t *bytes){
    *bytes=j->request.cache.text_bytes?j->request.cache.text_bytes:j->rendered_bytes;
    return j->request.cache.text_bytes?j->request.cache.text:j->rendered;
}
static bool token_control(lie_core *w,int32_t token,bool *control){
    uint32_t value=2;lie_error e={0};
    if(lie_model_token_is_control(w->model,token,&value,&e)!=LIE_OK||value>1)return false;
    *control=value!=0;return true;
}
/* Equal text is insufficient: a literal spelling and a framing token decode
 * to the same bytes. Match every control ID and its byte range before retaining
 * noncanonical BPE history. The already prepared suffix remains authoritative.
 * Exact physical prefixes avoid metadata reads and any retokenization. */
static bool cache_prefix_controls(lie_core *w,lie_job *j,const int32_t *saved,
                                  size_t count,size_t bytes,size_t *suffix){
    if(!j->text_complete||!j->text_offsets||bytes>j->rendered_bytes)return false;
    if(count<=j->tokens&&!memcmp(saved,j->prompt,count*sizeof(*saved))){
        if(j->text_offsets[count]!=bytes)return false;
        *suffix=count;return true;
    }
    size_t common=0;
    while(common<count&&common<j->tokens&&saved[common]==j->prompt[common])++common;
    size_t at=j->text_offsets[common],current=common;
    if(at>bytes)return false;
    for(size_t i=common;i<count;++i){
        char piece[LIE_CORE_TOKEN_BYTES];size_t n=0;bool special=false;lie_error e={0};
        if(lie_model_token_text(w->model,saved[i],piece,sizeof(piece),&n,&e)!=LIE_OK||
           !n||n>sizeof(piece)||n>bytes-at||memcmp(piece,j->rendered+at,n)||
           !token_control(w,saved[i],&special))return false;
        size_t end=at+n;
        if(current>=j->tokens)return false;
        if(special){
            if(j->text_offsets[current]!=at||j->text_offsets[current+1]!=end||
               j->prompt[current]!=saved[i])return false;
            ++current;
        }else{
            while(current<j->tokens&&j->text_offsets[current]<end){
                bool original_control=false;
                if(j->text_offsets[current+1]<=at||
                   !token_control(w,j->prompt[current],&original_control)||original_control)return false;
                if(j->text_offsets[current+1]>end)break;
                ++current;
            }
        }
        at=end;
    }
    if(at!=bytes)return false;
    *suffix=current;return true;
}
static bool rebuild_prompt(lie_core *w,lie_job *j,const lie_state *state,const lie_cache_metadata *m){
    const lie_state_layout *l=lie_state_description(state);
    size_t key_bytes;const char *key=lookup_text(j,&key_bytes);
    if(!j->text_lookup||!m->text_bytes||m->text_bytes>key_bytes||
       (m->flags&6u)!=(j->request.cache.flags&6u)||memcmp(m->text,key,m->text_bytes)||l->token_count>w->options.context||
       !j->text_complete||key_bytes!=j->rendered_bytes||memcmp(key,j->rendered,key_bytes))return false;
    size_t next=0;
    if(!cache_prefix_controls(w,j,lie_state_tokens(state),l->token_count,m->text_bytes,&next))return false;
    int32_t *tokens=malloc((size_t)w->options.context*sizeof(*tokens));if(!tokens)return false;
    memcpy(tokens,lie_state_tokens(state),l->token_count*sizeof(*tokens));
    size_t count=l->token_count;bool ok=true;
    if(next<j->tokens&&j->text_offsets[next]<m->text_bytes){
        /* The cache cuts an ordinary token. Encode only that token's remaining
         * literal bytes, then copy the rest of the canonical typed suffix. */
        const size_t bytes=j->text_offsets[next+1]-m->text_bytes;
        size_t n=0;lie_error error={0};
        ok=lie_model_tokenize_literal(w->model,j->rendered+m->text_bytes,bytes,
            tokens+count,w->options.context-count,&n,&error)==LIE_OK&&n<=w->options.context-count;
        size_t verified=0;
        for(size_t i=0;ok&&i<n;++i){
            char piece[LIE_CORE_TOKEN_BYTES];size_t used=0;bool control=false;
            ok=token_control(w,tokens[count+i],&control)&&!control&&
                lie_model_token_text(w->model,tokens[count+i],piece,sizeof(piece),&used,&error)==LIE_OK&&
                used&&used<=sizeof(piece)&&used<=bytes-verified&&
                !memcmp(piece,j->rendered+m->text_bytes+verified,used);
            if(ok)verified+=used;
        }
        ok=ok&&verified==bytes;if(ok)count+=n;
        ++next;
    }
    size_t suffix=j->tokens-next;
    ok=ok&&suffix<=w->options.context-count;
    if(ok&&suffix){memcpy(tokens+count,j->prompt+next,suffix*sizeof(*tokens));count+=suffix;}
    ok=ok&&j->output_limit<=w->options.context-count;
    for(size_t i=0;ok&&i<count;++i)if(tokens[i]<0||(uint32_t)tokens[i]>=w->info.model.vocab_tokens)ok=false;
    if(ok){pthread_mutex_lock(&j->gate);memcpy(j->prompt,tokens,count*sizeof(*tokens));j->tokens=count;j->info.prompt_tokens=(unsigned)count;
        pthread_mutex_unlock(&j->gate);
        /* Rebuild byte offsets against the exact saved history and new suffix. */
        free(j->rendered);j->rendered=NULL;j->rendered_bytes=j->rendered_capacity=0;free(j->text_offsets);j->text_offsets=NULL;
        j->text_complete=render_prompt(w,j);j->text_lookup=j->text_complete||j->request.cache.text_bytes;checkpoint_targets(w,j);
    }
    free(tokens);return ok;
}
static lie_status copy_ids(lie_job *j, bool prompt, int32_t *out, size_t cap, size_t *needed) {
    if (!j || !needed || (!out && cap)) return LIE_INVALID;
    pthread_mutex_lock(&j->gate);
    if (prompt && !j->info.prepared) { pthread_mutex_unlock(&j->gate);return LIE_INVALID; }
    *needed=prompt?j->tokens:j->info.output_tokens;
    lie_status rc=*needed>cap?LIE_BUFFER_SMALL:LIE_OK;
    if (rc==LIE_OK && *needed) memcpy(out,prompt?j->prompt:j->output_ids,*needed*sizeof(*out));
    pthread_mutex_unlock(&j->gate);return rc;
}
lie_status lie_job_prompt_tokens(lie_job *j, int32_t *out, size_t cap, size_t *needed) {
    return copy_ids(j,true,out,cap,needed);
}
lie_status lie_job_output_tokens(lie_job *j, int32_t *out, size_t cap, size_t *needed) {
    return copy_ids(j,false,out,cap,needed);
}
void lie_core_snapshot(lie_core *w, lie_core_info *out) {
    pthread_mutex_lock(&w->gate); *out=w->info; pthread_mutex_unlock(&w->gate);
}
lie_status lie_core_attention_dispatch_snapshot(lie_core *w,
    lie_attention_dispatch_info *out,lie_error *e) {
    if(!w||!out||out->abi_version!=LIE_ATTENTION_DISPATCH_ABI||out->struct_bytes!=sizeof(*out)){
        if(e)snprintf(e->message,sizeof(e->message),"invalid attention dispatch snapshot");
        return LIE_INVALID;
    }
    pthread_mutex_lock(&w->gate);*out=w->attention_dispatch;pthread_mutex_unlock(&w->gate);
    return LIE_OK;
}
static void publish_attention_dispatch(lie_core *w) {
    lie_attention_dispatch_info info;lie_attention_dispatch_info_init(&info);
    lie_error error={0};
    if(lie_model_attention_dispatch_snapshot(w->model,&info,&error)!=LIE_OK)
        lie_attention_dispatch_info_init(&info); /* Explicitly unavailable, never inferred zero work. */
    pthread_mutex_lock(&w->gate);w->attention_dispatch=info;pthread_mutex_unlock(&w->gate);
}
static void publish_outcome(lie_job *j, lie_job_finish finish, const char *message) {
    pthread_mutex_lock(&j->gate);
    j->info.finish=finish;
    if (message) snprintf(j->info.error,sizeof(j->info.error),"%s",message);
    pthread_mutex_unlock(&j->gate);
}
static void finish_job(lie_core *w, size_t index, lie_job_finish finish,
                       const char *message) {
  lie_job *j = w->jobs[index];
  lie_error error = {0}, preparation_error={0};
  if (j->ssd_ticket)
    lie_store_cancel(w->store, j->ssd_ticket);
  if (preparation_release(j,finish==LIE_FINISH_CANCEL?LIE_CANCELLED:LIE_BACKEND_FAILED,&preparation_error)!=LIE_OK) {
    poison(w,&preparation_error);
    finish=LIE_FINISH_BACKEND;
    message=preparation_error.message;
  }
  set_output_blocked(w, j, false);
  /* Detach under the cancellation gate. An external latch call cannot race
   * sequence destruction; no backend work runs while holding this gate. */
  pthread_mutex_lock(&j->gate);
  if(w->steering_path)j->info.finish=finish; /* Refuse controls once retirement begins. */
  if(j->steering.pending){
    j->steering.pending=false;j->steering.completed=j->steering.submitted;
    j->steering.status=finish==LIE_FINISH_BACKEND?LIE_BACKEND_FAILED:LIE_CANCELLED;
    snprintf(j->steering.error,sizeof(j->steering.error),"job retired before steering change applied");
  }
  if(j->schedule){
    j->schedule->terminal=true;
    for(size_t i=j->schedule->completed;i<j->schedule->count;++i)
      j->schedule->results[i].status=finish==LIE_FINISH_BACKEND?LIE_BACKEND_FAILED:LIE_CANCELLED;
  }
  lie_sequence *sequence = j->sequence;
  j->sequence = NULL;
  pthread_mutex_unlock(&j->gate);
  int32_t terminal_token=-1;
  if (sequence) {
    if(finish==LIE_FINISH_STOP&&!j->stop.matched) {
      int32_t observed=-1;
      if(lie_sequence_terminal_token(sequence,&observed,NULL)==LIE_OK&&observed>=0)
        terminal_token=observed;
    }
    if (finish == LIE_FINISH_CANCEL)
      lie_sequence_cancel(sequence);
    (void)lie_sequence_close(&sequence, &error);
    pthread_mutex_lock(&w->gate);
    --w->info.active;
    pthread_mutex_unlock(&w->gate);
  } else {
    pthread_mutex_lock(&w->gate);
    --w->info.queued;
    pthread_mutex_unlock(&w->gate);
  }
  /* Keep immutable physical input/output witnesses until the last consumer
   * reference; protocol/parser storage never belonged to this job. */
  /* Input policy remains immutable until the last consumer releases the job:
   * semantic events can be validated after the device owner retires. */
  free(j->rendered);
  j->rendered = NULL;
  j->rendered_bytes = j->rendered_capacity = 0;
  free(j->text_offsets);
  j->text_offsets = NULL;
  free(j->reporting_logits);
  j->reporting_logits = NULL;
  pthread_mutex_lock(&j->gate);
  j->info.finish = finish;
  j->info.retired = true;
  j->completion=(lie_job_completion_info){
    .abi_version=LIE_COMPLETION_ABI,.struct_bytes=sizeof(j->completion),
    .job_id=j->trace_id,.finish=finish,.output_tokens=j->info.output_tokens,
    .reasoning_tokens=j->info.reasoning_tokens,
    .pending_close_bytes=(uint32_t)j->reasoning.pending_bytes,
    .retired=true,.thinking=j->thinking_started,
    .reasoning_open=j->reasoning.active,
    .close_seen=j->thinking_started&&!j->reasoning.active,
    .has_answer=j->has_answer,.stop_string=j->stop.matched,.terminal_token=terminal_token,
    .answer_whitespace_only=j->has_answer&&!j->answer_non_whitespace};
  if (message)
    snprintf(j->info.error, sizeof(j->info.error), "%s", message);
  pthread_mutex_unlock(&j->gate);
  if (finish == LIE_FINISH_CANCEL)
    (void)lie_flow_cancel(j->flow);
  else if (finish == LIE_FINISH_INVALID || finish == LIE_FINISH_BACKEND)
    (void)lie_flow_fail(j->flow, (int)finish);
  else
    (void)lie_flow_finish(j->flow);
  /* Cancellation can expose a raw terminal during prefill. Semantic clients
   * wait for retired metadata and must be woken after numerical retirement. */
  signal_fd(lie_flow_fd(j->flow, LIE_FLOW_OUTPUT_READY));
  pthread_mutex_lock(&w->gate);
  trace_job_locked(w,j,LIE_TRACE_RETIRED,
      finish==LIE_FINISH_CANCEL?LIE_CANCELLED:
      finish==LIE_FINISH_BACKEND?LIE_BACKEND_FAILED:
      finish==LIE_FINISH_INVALID?LIE_INVALID:LIE_OK,j->position,0,0,true);
  w->jobs[index] = NULL;
  ++w->completions.retired_jobs;
  w->completions.last=j->completion;
  if(finish==LIE_FINISH_STOP&&!j->stop.matched){
    if(terminal_token>=0)++w->completions.stop_token_known;
    else ++w->completions.stop_token_unknown;
    if(!j->has_answer){
      if(j->reasoning.active)++w->completions.empty_open;
      else if(j->thinking_started)++w->completions.empty_closed;
      else ++w->completions.empty_no_reasoning;
    }
    if(j->completion.answer_whitespace_only)++w->completions.whitespace_only;
  }
  if (finish == LIE_FINISH_STOP || finish == LIE_FINISH_LENGTH)
    ++w->info.completed_requests;
  else if (finish == LIE_FINISH_CANCEL)
    ++w->info.cancelled_requests;
  else
    ++w->info.failed_requests;
  if (finish == LIE_FINISH_STOP && j->info.reasoning_tokens && !j->has_answer)
    ++w->info.reasoning_only_stops;
  if (finish == LIE_FINISH_LENGTH) {
    if (j->reasoning.active) ++w->info.length_in_reasoning;
    else ++w->info.length_in_answer;
  }
  pthread_mutex_unlock(&w->gate);
  signal_fd(w->notice);
  job_drop(j); /* No access to j after retiring the worker reference. */
}
static void poison(lie_core *w, const lie_error *error) {
    pthread_mutex_lock(&w->gate);
    w->info.state=LIE_FAILED;
    snprintf(w->info.error,sizeof(w->info.error),"%s",error->message);
    pthread_mutex_unlock(&w->gate); signal_fd(w->notice);
}
static lie_status steering_apply(lie_job *j,lie_error *e){
    if(!j->owner->steering_path)return LIE_OK;
    pthread_mutex_lock(&j->gate);bool pending=j->steering.pending;
    lie_steering_settings settings=j->steering.requested;uint64_t ticket=j->steering.submitted;
    pthread_mutex_unlock(&j->gate);if(!pending)return LIE_OK;
    lie_status rc=lie_sequence_change_steering(j->sequence,&settings,e);
    if(rc==LIE_OK&&steering_refresh(j,e)!=LIE_OK)rc=LIE_BACKEND_FAILED;
    if(rc==LIE_OK&&(j->steering.policy.settings.ffn!=settings.ffn||j->steering.policy.settings.attention!=settings.attention)){
      rc=LIE_BACKEND_FAILED;if(e)snprintf(e->message,sizeof(e->message),"steering change did not confirm requested scales");
    }
    pthread_mutex_lock(&j->gate);
    j->steering.pending=false;j->steering.completed=ticket;j->steering.status=rc;
    if(rc==LIE_OK)j->steering.applied_position=j->position;
    snprintf(j->steering.error,sizeof(j->steering.error),"%s",rc!=LIE_OK&&e?e->message:"");
    pthread_mutex_unlock(&j->gate);
    signal_fd(j->owner->notice);signal_fd(lie_flow_fd(j->flow,LIE_FLOW_OUTPUT_READY));
    /* Pure refusal leaves this job usable. A mutating provider failure is
     * fatal to the shared model and is propagated to the owner below. */
    return rc==LIE_BACKEND_FAILED?rc:LIE_OK;
}
static uint64_t steering_boundary(const lie_job *j){
    return j->schedule&&j->schedule->completed<j->schedule->count?
           j->schedule->steps[j->schedule->completed].position:UINT64_MAX;
}
/* Existing owner only. A plan is fixed before publication; no client polling
 * decides where a change occurs, and no speculative burst may cross it. */
static lie_status steering_schedule_apply(lie_job *j,lie_error *e){
    uint64_t boundary=steering_boundary(j);
    if(boundary>j->position)return LIE_OK;
    if(boundary<j->position){
      if(e)snprintf(e->message,sizeof(e->message),"steering schedule boundary %llu crossed at %u",(unsigned long long)boundary,j->position);
      return LIE_BACKEND_FAILED;
    }
    size_t index=j->schedule->completed;
    lie_status rc=lie_sequence_change_steering(j->sequence,&j->schedule->steps[index].settings,e);
    if(rc==LIE_OK&&steering_refresh(j,e)!=LIE_OK)rc=LIE_BACKEND_FAILED;
    if(rc==LIE_OK&&(j->steering.policy.settings.ffn!=j->schedule->steps[index].settings.ffn||
       j->steering.policy.settings.attention!=j->schedule->steps[index].settings.attention)){
      rc=LIE_BACKEND_FAILED;if(e)snprintf(e->message,sizeof(e->message),"steering schedule did not confirm requested scales");
    }
    pthread_mutex_lock(&j->gate);
    j->schedule->results[index]=(lie_steering_step_result){true,rc==LIE_OK,rc,j->position};
    ++j->schedule->completed;if(rc==LIE_OK)++j->schedule->applied;
    pthread_mutex_unlock(&j->gate);
    signal_fd(j->owner->notice);
    return rc;
}
static size_t steering_restore_limit(const lie_job *j){
    uint64_t boundary=steering_boundary(j);
    return boundary<j->tokens?(size_t)boundary:j->tokens;
}
static size_t prefill_add(const lie_core *w, const lie_job *j, size_t fed) {
    if (fed >= j->tokens || steering_boundary(j) <= fed) return 0;
    size_t add = j->tokens - fed;
    if (add > j->prefill.chunk_tokens) add = j->prefill.chunk_tokens;
    uint64_t boundary = steering_boundary(j);
    if (boundary - fed < add) add = (size_t)(boundary - fed);
    if (w->options.cache_policy.enabled) {
        if (j->checkpoint > fed && j->checkpoint - fed < add) add = j->checkpoint - fed;
        if (j->next_continued > fed && j->next_continued - fed < add) add = j->next_continued - fed;
    }
    return add;
}
static size_t prefill_lookahead(lie_core *w, const lie_job *j, size_t next) {
    size_t add = prefill_add(w, j, next);
    if (!add) return 0;
    /* Do not predict across a cache or scheduled mutation boundary. Its next
     * frontier is chosen after the corresponding owner action has completed. */
    if (w->options.cache_policy.enabled &&
        (next == j->checkpoint || next == j->next_continued)) return 0;
    pthread_mutex_lock(&w->gate);
    for (size_t i = 0; i < LIE_CORE_JOBS; ++i) {
        const lie_job *peer = w->jobs[i];
        if (!peer || peer == j || atomic_load(&peer->cancel)) continue;
        /* A current demand takes precedence over speculative I/O. Queued
         * work matters only when there is an available active sequence slot. */
        if ((!peer->sequence && w->info.active < w->options.max_active) ||
            (peer->sequence && peer->fed < peer->tokens && !peer->preparation_ticket)) {
            add = 0;
            break;
        }
    }
    pthread_mutex_unlock(&w->gate);
    return add;
}
static lie_status cache_step(lie_core *w,lie_job *j,bool restore,lie_cache_reason reason,lie_error *error) {
    if(!restore){lie_status checked=steering_refresh(j,error);if(checked!=LIE_OK)return checked;}
    size_t frontier=restore?j->tokens:j->position;
    int32_t *owned=NULL;const int32_t *tokens=j->prompt;
    if(!restore&&frontier>j->tokens){
        if(frontier-j->tokens>j->info.output_tokens)return LIE_INVALID;
        owned=malloc(frontier*sizeof(*owned));if(!owned)return LIE_OK;
        memcpy(owned,j->prompt,j->tokens*sizeof(*owned));memcpy(owned+j->tokens,j->output_ids,(frontier-j->tokens)*sizeof(*owned));tokens=owned;
    }
    lie_cache_metadata metadata={.reason=reason,.flags=j->request.cache.flags&~6u,.trailer=j->request.cache.trailer,.trailer_bytes=j->request.cache.trailer_bytes};
    if(j->text_complete&&j->text_offsets&&frontier<=w->options.context){metadata.text=j->rendered;metadata.text_bytes=j->text_offsets[frontier];}
    if(frontier==j->tokens&&j->request.cache.text_bytes){metadata.text=j->request.cache.text;metadata.text_bytes=j->request.cache.text_bytes;metadata.flags=j->request.cache.flags;}
    if(restore&&j->text_lookup){const lie_cache_metadata *m=NULL;
        size_t key_bytes;const char *key=lookup_text(j,&key_bytes);
        lie_state *candidate=lie_prefix_cache_match_text_scope(&w->cache,key,key_bytes,j->request.cache.flags,j->cache_scope,&m);
        if(candidate)(void)rebuild_prompt(w,j,candidate,m);
        tokens=j->prompt;
    }
    pthread_mutex_lock(&w->gate);
    w->dispatch=j;j->executing=true;
    w->info.executor_phase=restore?LIE_EXECUTOR_RESTORE:LIE_EXECUTOR_CAPTURE;
    trace_job_locked(w,j,restore?LIE_TRACE_RESTORE_BEGIN:LIE_TRACE_CAPTURE_BEGIN,
                       LIE_OK,j->position,0,0,true);
    pthread_mutex_unlock(&w->gate);
    uint64_t start=0,end=0;bool a=clock_ns(&start);unsigned reused=0;
    lie_status rc=restore?lie_prefix_cache_restore_scope(&w->cache,j->sequence,j->prompt,steering_restore_limit(j),w->options.cache_policy.enabled?1:j->prefill.chunk_tokens,j->request.cache.flags,j->cache_scope,&reused,error):
        lie_prefix_cache_capture_scope(&w->cache,j->sequence,tokens,frontier,w->options.cache_policy.enabled?&metadata:NULL,
                                        w->options.cache_policy.enabled&&frontier>j->tokens?j->tokens:0,j->request.cache.flags,j->cache_scope,error);
    /* A provider may decline a particular live frontier (for example a
     * decode-pending cycle) while still supporting completed prefill state.
     * This is a skipped checkpoint, never a failed inference request. */
    if(!restore&&rc==LIE_UNSUPPORTED){++w->cache.info.skipped;rc=LIE_OK;goto capture_done;}
    if(!restore&&rc==LIE_OK&&w->store){
        lie_state *state=lie_prefix_cache_find_scope(&w->cache,tokens,frontier,j->cache_scope),*temporary=NULL;
        if(!state){lie_state_layout layout;uint64_t bytes=0;
            rc=lie_state_plan(j->sequence,&layout,&bytes,error);
            if(rc==LIE_UNSUPPORTED){rc=LIE_OK;goto capture_done;}
            if(rc==LIE_OK&&layout.token_count!=frontier){rc=LIE_BACKEND_FAILED;snprintf(error->message,sizeof(error->message),"SSD capture token frontier mismatch");}
            if(rc==LIE_OK&&lie_store_can_write(w->store,bytes)){
                rc=lie_state_capture(j->sequence,&layout,w->options.ssd.staging_bytes,&temporary,error);
                if(rc==LIE_RESOURCE_LIMIT)rc=LIE_OK;
                if(rc==LIE_UNSUPPORTED){++w->cache.info.skipped;rc=LIE_OK;goto capture_done;}
                if(temporary&&(!lie_state_scope_equal(temporary,j->cache_scope)||memcmp(lie_state_tokens(temporary),tokens,frontier*sizeof(*tokens)))){
                    lie_state_destroy(&temporary);rc=LIE_BACKEND_FAILED;snprintf(error->message,sizeof(error->message),"SSD capture token contents mismatch");}
                if(temporary)(void)lie_state_compress(&temporary,w->options.ssd.staging_bytes);
                state=temporary;
            }
        }
        if(state)(void)lie_store_write_prompt(w->store,state,&metadata,
                                             w->options.cache_policy.enabled&&frontier>j->tokens?j->tokens:0,j->request.cache.flags);
        lie_state_destroy(&temporary);
    }
capture_done:
    bool b=clock_ns(&end);
    pthread_mutex_lock(&j->gate);
    if(!a||!b||end<start)j->info.timing_valid=false;
    else if(restore)j->info.cache_restore_ns=end-start;
    else j->info.cache_capture_ns+=end-start;
    if(restore&&rc==LIE_OK){j->fed=reused;j->position=reused;j->info.cached_tokens=reused;
        uint32_t interval=lie_cache_continued_step(&w->options.cache_policy);
        j->next_continued=interval?((reused/interval)+1)*(size_t)interval:0;
        lie_state *state=lie_prefix_cache_find_scope(&w->cache,j->prompt,reused,j->cache_scope);
        const lie_cache_metadata *m=lie_prefix_cache_record(&w->cache,state);
        if(m){lie_cache_metadata_clear(&j->restored_metadata);(void)lie_cache_metadata_copy(&j->restored_metadata,m);}
    }
    pthread_mutex_unlock(&j->gate);
    bool restored=restore&&rc==LIE_OK;
    if(restored)rc=steering_refresh(j,error);
    pthread_mutex_lock(&w->gate);
    w->info.cache=w->cache.info;w->info.executor_phase=LIE_EXECUTOR_IDLE;
    if(restored)lie_throughput_cache(&w->throughput,reused);
    if(w->diagnostics.enabled){
        bool valid=a&&b&&end>=start;
        lie_throughput_record(restore?&w->diagnostics.restore:&w->diagnostics.capture,
            restore&&rc==LIE_OK?reused:0,valid?end-start:0,valid,rc!=LIE_OK);
        if(!valid)w->diagnostics.valid=false;
    }
    trace_job_locked(w,j,restore?LIE_TRACE_RESTORE_END:LIE_TRACE_CAPTURE_END,
                      rc,j->position,restore?reused:0,a&&b&&end>=start?end-start:0,
                      a&&b&&end>=start);
    j->executing=false;w->dispatch=NULL;
    pthread_mutex_unlock(&w->gate);
    if(!restore&&rc==LIE_OK)j->last_capture=frontier;
    free(owned);return rc;
}
static bool ssd_collect(lie_core *w){
    lie_store_result result={0};if(!lie_store_take(w->store,&result))return false;
    lie_job *j=NULL;
    if(result.read){pthread_mutex_lock(&w->gate);
        for(unsigned i=0;i<LIE_CORE_JOBS;++i)if(w->jobs[i]&&w->jobs[i]->ssd_ticket==result.ticket){j=w->jobs[i];break;}
        pthread_mutex_unlock(&w->gate);
    }
    if(j){j->ssd_ticket=0;j->ssd_checked=true;
        pthread_mutex_lock(&j->gate);j->info.ssd_read_ns=result.read_ns;pthread_mutex_unlock(&j->gate);
    }
    if(j&&result.state&&!atomic_load(&j->cancel)&&!atomic_load(&w->stop)){
        lie_core_info info;lie_core_snapshot(w,&info);lie_error error={0};lie_state_layout expected;
        const lie_state_layout *layout=lie_state_description(result.state);
        /* Complete file validation precedes this model geometry check. Both
         * are nonmutating; only a compatible admitted upload is fatal on error. */
        /* Text keys can reuse a saved tokenization longer than a fresh BPE
         * pass. Rebuild first, then bound by that exact physical history;
         * schedules keep text reconstruction disabled and their physical
         * steering boundaries remain exact. */
        bool text_ok=lie_state_scope_equal(result.state,j->cache_scope)&&
            (!j->text_lookup||rebuild_prompt(w,j,result.state,&result.metadata))&&layout->token_count<=steering_restore_limit(j);
        lie_status rc=info.state==LIE_READY&&text_ok?lie_sequence_state_describe(j->sequence,layout,&expected,&error):LIE_INVALID;
        if(rc==LIE_OK&&lie_state_layout_equal(layout,&expected)){
            pthread_mutex_lock(&w->gate);w->dispatch=j;j->executing=true;w->info.executor_phase=LIE_EXECUTOR_RESTORE;pthread_mutex_unlock(&w->gate);
            uint64_t start=0,end=0;bool a=clock_ns(&start);rc=lie_state_restore(j->sequence,result.state,&error);bool b=clock_ns(&end);
            pthread_mutex_lock(&j->gate);
            if(!a||!b||end<start||end-start>UINT64_MAX-j->info.cache_restore_ns)j->info.timing_valid=false;
            else j->info.cache_restore_ns+=end-start;
            if(rc==LIE_OK){j->fed=j->position=layout->token_count;j->info.cached_tokens=layout->token_count;
                j->info.ssd_cached_tokens=layout->token_count;
                uint32_t interval=lie_cache_continued_step(&w->options.cache_policy);
                j->next_continued=interval?((j->position/interval)+1)*(size_t)interval:0;
                lie_cache_metadata_clear(&j->restored_metadata);(void)lie_cache_metadata_copy(&j->restored_metadata,&result.metadata);
                if(j->fed>=j->checkpoint)j->capture_checked=true;}
            pthread_mutex_unlock(&j->gate);
            bool restored=rc==LIE_OK;
            if(restored)rc=steering_refresh(j,&error);
            pthread_mutex_lock(&w->gate);
            if(restored)lie_throughput_cache(&w->throughput,layout->token_count);
            if(w->diagnostics.enabled){bool valid=a&&b&&end>=start;
                lie_throughput_record(&w->diagnostics.restore,restored?layout->token_count:0,
                    valid?end-start:0,valid,rc!=LIE_OK);
                if(!valid)w->diagnostics.valid=false;}
            w->dispatch=NULL;j->executing=false;w->info.executor_phase=LIE_EXECUTOR_IDLE;pthread_mutex_unlock(&w->gate);
            if(rc==LIE_OK){lie_prefix_cache_insert(&w->cache,result.state);
                (void)lie_prefix_cache_metadata(&w->cache,result.state,&result.metadata);}
            else if(rc!=LIE_CANCELLED)poison(w,&error);
        }else if(rc!=LIE_OK&&rc!=LIE_INVALID&&rc!=LIE_UNSUPPORTED&&rc!=LIE_CANCELLED)poison(w,&error);
    }
    lie_store_result_release(w->store,&result);return true;
}
/* Mutate only the independently owned admission arena. Remove an entire old
 * turn so function results cannot outlive the corresponding assistant calls. */
static bool truncate_turn(lie_core_request *r) {
  size_t latest = SIZE_MAX, first = SIZE_MAX;
  for (size_t i = 0; i < r->chat.count; ++i) {
    if (r->chat.messages[i].role == LIE_CHAT_USER)
      latest = i;
    if (first == SIZE_MAX && r->chat.messages[i].role != LIE_CHAT_SYSTEM)
      first = i;
  }
  if (latest == SIZE_MAX)
    latest = r->chat.count - 1;
  if (first == SIZE_MAX || first >= latest)
    return false;
  size_t end = first + 1;
  while (end < latest && r->chat.messages[end].role != LIE_CHAT_USER)
    ++end;
  size_t map[LIE_CHAT_MAX_MESSAGES], count = 0;
  lie_chat_message *messages = (lie_chat_message *)r->chat.messages;
  lie_chat_details *details = (lie_chat_details *)r->chat.details;
  for (size_t i = 0; i < r->chat.count; ++i) {
    map[i] = SIZE_MAX;
    if (i >= first && i < end && messages[i].role != LIE_CHAT_SYSTEM)
      continue;
    map[i] = count;
    messages[count] = messages[i];
    details[count] = details[i];
    ++count;
  }
  lie_image_input *images = (lie_image_input *)r->images;
  size_t image_count = 0;
  for (size_t i = 0; i < r->image_count; ++i)
    if (map[images[i].message_index] != SIZE_MAX) {
      images[image_count] = images[i];
      images[image_count++].message_index = map[images[i].message_index];
    }
  r->chat.count = count;
  r->image_count = image_count;
  if (!image_count)
    r->images = NULL;
  return true;
}
/* Verify the provider's physical suffix against the same description used by
 * both channel decoders. Admission-only metadata work, before any sequence or
 * prefill; token IDs and stop semantics remain the provider's responsibility. */
static lie_status validate_reasoning_close(lie_core *w, lie_job *j, lie_error *e) {
  const char *expected = j->reasoning_format.close_text;
  size_t expected_bytes = strlen(expected), matched = 0;
  if (!expected_bytes || !j->reasoning_close_count ||
      j->reasoning_close_count > LIE_REASONING_CLOSE_MAX) goto mismatch;
  for (size_t i = 0; i < j->reasoning_close_count; ++i) {
    int32_t token = j->reasoning_close[i];
    if (token < 0 || (uint32_t)token >= w->info.model.vocab_tokens) goto mismatch;
    uint32_t stop = 0;
    lie_status rc = lie_model_token_is_stop(w->model, token, &stop, e);
    if (rc != LIE_OK) return rc;
    if (stop) goto mismatch;
    char text[LIE_REASONING_CLOSE_BYTES + 1];
    size_t bytes = 0;
    rc = lie_model_token_text(w->model, token, text, sizeof(text), &bytes, e);
    if (rc != LIE_OK) return rc;
    if (!bytes || bytes > expected_bytes - matched ||
        memcmp(expected + matched, text, bytes)) goto mismatch;
    matched += bytes;
  }
  if (matched == expected_bytes) return LIE_OK;
mismatch:
  snprintf(e->message, sizeof(e->message), "model_reasoning_close_format_mismatch");
  return LIE_UNSUPPORTED;
}
static bool step(lie_core *w, size_t index) {
  lie_job *j = w->jobs[index];
  if (!j)
    return false;
  bool changed=false;
  lie_error error = {0};
  lie_core_info wi;
  lie_core_snapshot(w, &wi);
  if (j->preparation_ticket && (atomic_load(&j->cancel)||atomic_load(&w->stop)||wi.state==LIE_FAILED)) {
    lie_status retiring=wi.state==LIE_FAILED?LIE_BACKEND_FAILED:LIE_CANCELLED;
    if (preparation_release(j,retiring,&error)!=LIE_OK) {
      poison(w,&error);finish_job(w,index,LIE_FINISH_BACKEND,error.message);return true;
    }
    /* Detaching the pending plan permits the existing shutdown capture of
     * the last completed frontier. Independent I/O storage still drains. */
  }
  if (j->capture_pending && !atomic_load(&j->cancel) &&
      wi.state != LIE_FAILED) {
    lie_store_info store;
    lie_store_snapshot(w->store, &store);
    if (store.pending)
      return false;
    lie_cache_reason reason = j->capture_pending;
    j->capture_pending = LIE_CACHE_UNKNOWN;
    lie_status rc = cache_step(w, j, false, reason, &error);
    if (rc != LIE_OK && rc != LIE_CANCELLED) {
      poison(w, &error);
      finish_job(w, index, LIE_FINISH_BACKEND, error.message);
      return true;
    }
    if (j->finish_pending) {
      finish_job(w, index, j->info.finish, NULL);
      return true;
    }
    return true;
  }
  if (atomic_load(&w->stop) && !atomic_load(&j->cancel) && j->sequence &&
      !wi.error[0] && w->options.cache_policy.enabled &&
      w->options.cache_policy.capture_finish && !j->shutdown_saved &&
      (w->options.prefix_cache_bytes || w->store) && j->position &&
      j->position >= w->options.cache_policy.min_tokens) {
    j->shutdown_saved = true;
    j->capture_pending = LIE_CACHE_SHUTDOWN;
    return true;
  }
  if (atomic_load(&j->cancel) || atomic_load(&w->stop)) {
    finish_job(w, index, LIE_FINISH_CANCEL, "cancelled");
    return true;
  }
  if (wi.state == LIE_FAILED) {
    finish_job(w, index, LIE_FINISH_BACKEND, "backend_failed");
    return true;
  }
  if (!j->sequence) {
    if (wi.active >= w->options.max_active)
      return false;
    j->prompt = malloc((size_t)w->options.context * sizeof(*j->prompt));
    if (!j->prompt) {
      finish_job(w, index, LIE_FINISH_BACKEND, "allocation_failed");
      return true;
    }
    lie_core_request *r = &j->request;
    if (r->image_count) {
      uint64_t pixels = 0, bytes = 0;
      for (size_t k = 0; k < r->image_count; ++k) {
        lie_image_dimensions d;
        if (lie_image_inspect(&r->images[k], &d, &error) != LIE_OK ||
            !(wi.vision.format_mask & (1u << r->images[k].format))) {
          finish_job(w, index, LIE_FINISH_INVALID,
                     "unsupported image encoding");
          return true;
        }
        pixels += (uint64_t)d.width * d.height;
        bytes += r->images[k].bytes;
      }
      if (pixels > wi.vision.max_pixels ||
          bytes > wi.vision.max_encoded_bytes) {
        finish_job(w, index, LIE_FINISH_INVALID, "model image budget exceeded");
        return true;
      }
    }
    const lie_chat_tool *tools = r->chat.tools;
    size_t tool_count =
        r->tool_choice == LIE_TOOLS_NONE ? 0 : r->chat.tool_count;
    if (r->tool_choice == LIE_TOOLS_NAMED) {
      size_t k = 0;
      while (k < r->chat.tool_count &&
             strcmp(r->chat.tools[k].name, r->named_tool))
        ++k;
      if (k == r->chat.tool_count) {
        finish_job(w, index, LIE_FINISH_INVALID, "invalid_tool_choice");
        return true;
      }
      tools = &r->chat.tools[k];
      tool_count = 1;
    }
    lie_status rc = LIE_OK;
    lie_vision_prompt *vision = NULL;
    if (r->kind == LIE_INPUT_TOKENS) {
      j->tokens = r->token_count;
      if (j->tokens > w->options.context)
        rc = LIE_BUFFER_SMALL;
      else
        memcpy(j->prompt, r->tokens, j->tokens * sizeof(*j->prompt));
    } else if (r->kind == LIE_INPUT_TEXT) {
      rc = lie_model_tokenize(w->model, r->text, r->text_bytes, j->prompt,
                              w->options.context, &j->tokens, &error);
    } else {
      do {
        const lie_chat_template input = {r->chat.messages,
                                         r->chat.details,
                                         r->chat.count,
                                         tools,
                                         tool_count,
                                         r->tool_choice >= LIE_TOOLS_REQUIRED ||
                                             r->chat.require_tool_call,
                                         r->chat.reasoning};
        rc = r->image_count
                 ? lie_model_prepare_vision(
                       w->model, &input, r->images, r->image_count, j->prompt,
                       w->options.context, &j->tokens, &vision, &error)
                 : lie_model_chat_tokens_ex(w->model, &input, j->prompt,
                                            w->options.context, &j->tokens,
                                            &error);
        bool overflow =
            rc == LIE_BUFFER_SMALL ||
            (rc == LIE_OK &&
             (j->tokens >= w->options.context ||
              (!j->automatic_output &&
               r->max_tokens > w->options.context - j->tokens)));
        if (!overflow || !r->truncate_oldest)
          break;
        if (vision)
          (void)lie_vision_prompt_close(&vision, NULL);
        if (!truncate_turn(r))
          break;
        error = (lie_error){0};
      } while (true);
    }
    if (rc != LIE_OK || !j->tokens || j->tokens >= w->options.context ||
        (!j->automatic_output &&
         j->request.max_tokens > w->options.context - j->tokens)) {
      if (vision)
        (void)lie_vision_prompt_close(&vision, NULL);
      if (rc == LIE_BACKEND_FAILED)
        poison(w, &error);
      finish_job(
          w, index,
          rc == LIE_BACKEND_FAILED ? LIE_FINISH_BACKEND : LIE_FINISH_INVALID,
          rc == LIE_OK || rc == LIE_BUFFER_SMALL ? "context_budget_exceeded"
                                                 : error.message);
      return true;
    }
    if (j->automatic_output && j->output_limit > w->options.context - j->tokens)
      j->output_limit = (unsigned)(w->options.context - j->tokens);
    if (r->chat.reasoning.budget_tokens &&
        r->chat.reasoning.mode == LIE_THINKING_ON) {
      unsigned budget = r->chat.reasoning.budget_tokens;
      rc = lie_model_reasoning_close_tokens(w->model, j->reasoning_close,
          LIE_REASONING_CLOSE_MAX, &j->reasoning_close_count, &error);
      if (rc == LIE_OK) rc = validate_reasoning_close(w, j, &error);
      /* A server default is an upper bound. A smaller request/output context
       * must not become invalid merely because it inherited that default.
       * Explicit client budgets retain their strict validation below. */
      if (rc == LIE_OK && j->reasoning_close_count &&
          j->reasoning_close_count <= LIE_REASONING_CLOSE_MAX &&
          j->reasoning_budget_inherited) {
        if (budget >= j->output_limit)
          budget = j->output_limit - 1;
        /* A model may declare more than the closing marker: its full answer
         * separator must also fit the inherited ceiling. Never turn a server
         * default into an invalid request or force only part of that sequence. */
        if (budget < j->reasoning_close_count) {
          budget = 0;
          j->reasoning_close_count = 0;
        }
        j->request.chat.reasoning.budget_tokens = budget;
      }
      if (rc != LIE_OK || (budget&&!j->reasoning_close_count) ||
          j->reasoning_close_count > LIE_REASONING_CLOSE_MAX ||
          (budget&&(budget < j->reasoning_close_count || budget >= j->output_limit))) {
        if (vision) (void)lie_vision_prompt_close(&vision, NULL);
        if (rc == LIE_BACKEND_FAILED) poison(w, &error);
        finish_job(w, index, rc == LIE_BACKEND_FAILED ? LIE_FINISH_BACKEND
                                                     : LIE_FINISH_INVALID,
                   rc == LIE_OK ? "reasoning_budget_requires_close_and_answer_room"
                                : error.message);
        return true;
      }
      pthread_mutex_lock(&j->gate);
      j->info.reasoning_token_limit = budget;
      pthread_mutex_unlock(&j->gate);
    }
    if(j->schedule&&j->schedule->steps[j->schedule->count-1].position>=j->tokens+j->output_limit){
      if(vision)(void)lie_vision_prompt_close(&vision,NULL);
      finish_job(w,index,LIE_FINISH_INVALID,"steering_schedule_outside_generation");return true;
    }
    for (size_t k = 0; k < j->tokens; ++k)
      if (j->prompt[k] < 0 || (uint32_t)j->prompt[k] >= wi.model.vocab_tokens) {
        if (vision)
          (void)lie_vision_prompt_close(&vision, NULL);
        finish_job(w, index, LIE_FINISH_INVALID, "invalid_prompt_token");
        return true;
      }
    lie_sequence *sequence = NULL;
    rc = lie_sequence_create(w->model, &sequence, &error);
    if (rc != LIE_OK) {
      if (vision)
        (void)lie_vision_prompt_close(&vision, NULL);
      if (rc == LIE_BACKEND_FAILED)
        poison(w, &error);
      finish_job(w, index, LIE_FINISH_BACKEND, error.message);
      return true;
    }
    rc = vision ? lie_vision_prompt_cache_scope(vision, j->semantic_scope, &error)
                : LIE_OK;
    if (rc == LIE_OK && j->prefill.chunk_tokens != j->prefill.capacity_tokens) {
      /* Chunk boundaries may change provider rounding. Keep the existing scope
       * byte-identical for the old capacity==chunk path; otherwise bind the
       * immutable job choice before composing vision/steering cache identity. */
      unsigned char input[52] = {'L','I','E','-','P','R','E','F','I','L','L',1};
      unsigned char scope[32]; unsigned bytes = 0;
      memcpy(input + 16, j->semantic_scope, 32);
      for (unsigned k=0;k<4;++k)
        input[48+k]=(unsigned char)(j->prefill.chunk_tokens>>(8*k));
      if (!EVP_Digest(input,sizeof(input),scope,&bytes,EVP_sha256(),NULL) || bytes!=32) {
        rc=LIE_RESOURCE_LIMIT;
        snprintf(error.message,sizeof(error.message),"prefill cache identity unavailable");
      } else memcpy(j->semantic_scope,scope,32);
    }
    memcpy(j->cache_scope,j->semantic_scope,32);
    if (rc == LIE_OK && vision)
      rc = lie_sequence_attach_vision(sequence, vision, &error);
    if (vision)
      (void)lie_vision_prompt_close(&vision, NULL);
    if (rc == LIE_OK && j->prefill.chunk_tokens != j->prefill.capacity_tokens)
      rc = lie_sequence_configure_prefill(sequence, j->prefill.chunk_tokens,
                                          j->semantic_scope, &error);
    if (rc == LIE_OK && w->steering_path) {
      unsigned char combined[32];
      rc = lie_sequence_steering_cache_scope(sequence, j->semantic_scope, combined, &error);
      if (rc == LIE_OK) memcpy(j->cache_scope, combined, sizeof(combined));
    }
    if (rc == LIE_OK)
      rc = lie_sequence_configure(sequence, &j->request.generation, &error);
    if (rc == LIE_OK && r->eos_policy != LIE_EOS_STOP)
      rc = lie_sequence_set_eos_policy(sequence, r->eos_policy, &error);
    if (rc == LIE_OK) {
      lie_generation_constraints constraints = {
          .format = r->format,
          .schema_json = r->schema_json,
          .strict = r->strict,
          .required =
              r->tool_choice >= LIE_TOOLS_REQUIRED || r->chat.require_tool_call,
          .parallel = r->parallel_tool_calls,
          .thinking = r->kind == LIE_INPUT_MESSAGES &&
                      r->chat.reasoning.mode == LIE_THINKING_ON};
      /* Share required/strict admission with formatting and the sampler.
       * Only the provider selects its model syntax; the core needs no model
       * name, vocabulary or upstream types to decide whether to constrain. */
      lie_tool_format_plan plan;
      lie_tool_format_plan_init(&plan);
      rc = lie_tool_format_select(tools, tool_count, constraints.required, NULL,
                                  LIE_TOOL_FORMAT_JSON, &plan, &error);
      if (rc == LIE_OK && plan.constrained) {
        constraints.tools = tools;
        constraints.tool_count = tool_count;
      }
      if (rc == LIE_OK && (r->format != LIE_FORMAT_TEXT || plan.constrained))
        rc = lie_sequence_constrain(sequence, &constraints, &error);
    }
    if (rc == LIE_OK && r->generation.logprobs) {
      j->reporting_logits =
          calloc(wi.model.vocab_tokens, sizeof(*j->reporting_logits));
      if (!j->reporting_logits) {
        rc = LIE_RESOURCE_LIMIT;
        snprintf(error.message, sizeof(error.message),
                 "logprob_allocation_failed");
      }
    }
    if (rc != LIE_OK) {
      lie_error close_error = {0};
      lie_status closed = lie_sequence_close(&sequence, &close_error);
      if (closed != LIE_OK || rc == LIE_BACKEND_FAILED)
        poison(w, closed != LIE_OK ? &close_error : &error);
      finish_job(w, index,
                 rc == LIE_BACKEND_FAILED || closed != LIE_OK
                     ? LIE_FINISH_BACKEND
                     : LIE_FINISH_INVALID,
                 error.message);
      return true;
    }
    pthread_mutex_lock(&w->gate);
    --w->info.queued;
    ++w->info.active;
    pthread_mutex_unlock(&w->gate);
    pthread_mutex_lock(&j->gate);
    j->sequence = sequence;
    if (atomic_load(&j->cancel))
      lie_sequence_cancel(sequence);
    j->info.prompt_tokens = (unsigned)j->tokens;
    j->info.output_token_limit = j->output_limit;
    j->info.prepared = true;
    j->info.prefill_timing_scope=w->preparation.submit?LIE_TIMING_PREPARED_PHASES:LIE_TIMING_EXECUTOR_CALLS;
    changed=true;
    checkpoint_targets(w, j);
    pthread_mutex_unlock(&j->gate);
    rc=steering_schedule_apply(j,&error);
    if(rc==LIE_OK)rc=steering_refresh(j,&error);
    if(rc!=LIE_OK){if(rc==LIE_BACKEND_FAILED)poison(w,&error);finish_job(w,index,rc==LIE_BACKEND_FAILED?LIE_FINISH_BACKEND:rc==LIE_CANCELLED?LIE_FINISH_CANCEL:LIE_FINISH_INVALID,error.message);return true;}
    if (w->store || ((w->options.prefix_cache_bytes || w->store) &&
                     w->options.cache_policy.enabled &&
                     w->options.cache_policy.text_prefix &&
                     j->request.kind != LIE_INPUT_TOKENS)) {
      j->text_complete = render_prompt(w, j);
      j->text_lookup = !j->schedule && !j->request.image_count &&
                       j->request.kind != LIE_INPUT_TOKENS &&
                       w->options.cache_policy.enabled &&
                       w->options.cache_policy.text_prefix &&
                       (j->text_complete || j->request.cache.text_bytes);
    }
    signal_fd(w->notice);
  }
  if (atomic_load(&j->cancel)) {
    finish_job(w, index, LIE_FINISH_CANCEL, "cancelled");
    return true;
  }
  if (w->options.prefix_cache_bytes && !j->cache_checked) {
    j->cache_checked = true;
    changed=true;
    lie_status rc = cache_step(w, j, true, LIE_CACHE_UNKNOWN, &error);
    if (rc != LIE_OK) {
      if (rc != LIE_CANCELLED)
        poison(w, &error);
      finish_job(w, index,
                 rc == LIE_CANCELLED ? LIE_FINISH_CANCEL : LIE_FINISH_BACKEND,
                 error.message);
      return true;
    }
    if (j->fed >= j->checkpoint)
      j->capture_checked = true;
    if (atomic_load(&j->cancel)) {
      finish_job(w, index, LIE_FINISH_CANCEL, "cancelled");
      return true;
    }
  }
  if (w->store && !j->ssd_checked && !j->fed) {
    if (j->ssd_ticket)
      return false;
    size_t key_bytes;
    const char *key = lookup_text(j, &key_bytes);
    j->ssd_ticket =
        j->text_lookup
            ? lie_store_read_text_scoped_key(w->store, key, key_bytes,
                                      w->options.cache_policy.enabled?1u:j->prefill.chunk_tokens,
                                      j->request.cache.flags,j->cache_scope)
            : lie_store_read_scoped_key(w->store, j->prompt, steering_restore_limit(j),
                                        w->options.cache_policy.enabled?1u:j->prefill.chunk_tokens,
                                        j->request.cache.flags, j->cache_scope);
    if (j->ssd_ticket)
      return true;
    lie_store_info store;
    lie_store_snapshot(w->store, &store);
    if (store.pending)
      return changed;      /* Other rows may still prefill/decode. */
    j->ssd_checked = true; /* Allocation/budget refusal before any mutation. */
  }
  if(!j->preparation_ticket) {
  if(steering_apply(j,&error)!=LIE_OK){
    poison(w,&error);finish_job(w,index,LIE_FINISH_BACKEND,error.message);return true;
  }
  lie_status planned=steering_schedule_apply(j,&error);
  if(planned!=LIE_OK){
    if(planned==LIE_BACKEND_FAILED)poison(w,&error);
    finish_job(w,index,planned==LIE_BACKEND_FAILED?LIE_FINISH_BACKEND:planned==LIE_CANCELLED?LIE_FINISH_CANCEL:LIE_FINISH_INVALID,error.message);return true;
  }
  }
  if (j->fed < j->tokens) {
    size_t add = prefill_add(w, j, j->fed);
    if (w->preparation.submit) {
      if (!j->preparation_ticket) {
        if (w->prefill_clock.serial==UINT64_MAX) {
          snprintf(error.message,sizeof(error.message),"prefill_preparation_identity_exhausted");
          poison(w,&error);finish_job(w,index,LIE_FINISH_BACKEND,error.message);return true;
        }
        uint64_t start=0,ticket=0;bool valid=clock_ns(&start);
        lie_status rc=w->preparation.submit(j->sequence,j->prompt,j->fed+add,&ticket,&error);
        if (rc==LIE_RESOURCE_LIMIT && w->preparation_outstanding) return changed;
        if (rc!=LIE_OK || !ticket) {
          if (!error.message[0]) snprintf(error.message,sizeof(error.message),"prefill_preparation_admission_failed");
          poison(w,&error);finish_job(w,index,LIE_FINISH_BACKEND,error.message);return true;
        }
        j->preparation_ticket=ticket;j->preparation_count=add;
        ++w->preparation_outstanding;
        if (!lie_work_clock_begin(&w->prefill_clock,start,valid,&j->preparation_clock)) abort();
        j->preparation_timed=true;
        pthread_mutex_lock(&w->gate);
        w->throughput.prefill.active=w->prefill_clock.info.active;
        pthread_mutex_unlock(&w->gate);
        /* Give other ready jobs a turn even for an already cached row. */
        return true;
      }
      add=j->preparation_count;
      bool ready=false;
      lie_status rc=w->preparation.ready(w->model,j->preparation_ticket,&ready,&error);
      if (rc==LIE_OK && !ready) return changed;
      if (rc==LIE_OK && w->preparation.lookahead && !atomic_load(&j->cancel)) {
        size_t next= j->fed + add;
        size_t ahead=prefill_lookahead(w,j,next);
        if(ahead) {
          lie_error hint_error={0};
          lie_status hint=w->preparation.lookahead(j->sequence,j->preparation_ticket,
              j->prompt,next+ahead,&hint_error);
          if(hint==LIE_OK) ++w->preparation_outstanding;
          else if(hint!=LIE_RESOURCE_LIMIT) {rc=hint;error=hint_error;}
        }
      }
      if (rc==LIE_OK) rc=w->preparation.bind(j->sequence,j->preparation_ticket,&error);
      if (rc!=LIE_OK) {
        if (rc!=LIE_CANCELLED) poison(w,&error);
        finish_job(w,index,rc==LIE_CANCELLED?LIE_FINISH_CANCEL:LIE_FINISH_BACKEND,error.message);
        return true;
      }
    }
    begin_call(w, j, true);
    pthread_mutex_lock(&w->gate);
    trace_job_locked(w,j,LIE_TRACE_PREFILL_BEGIN,LIE_OK,j->position,
                       (uint32_t)add,0,true);
    pthread_mutex_unlock(&w->gate);
    uint64_t started = 0;
    bool started_ok = clock_ns(&started);
    lie_status rc =
        lie_sequence_prefill(j->sequence, j->prompt, j->fed + add, &error);
    record_call(j, true, started_ok, started, (unsigned)add,rc == LIE_OK ? (unsigned)add : 0,rc);
    lie_error release_error={0};
    if (preparation_release(j,rc,&release_error)!=LIE_OK) {
      rc=LIE_BACKEND_FAILED;error=release_error;
    }
    publish_attention_dispatch(w);
    if (rc != LIE_OK) {
      if (rc != LIE_CANCELLED) {
        if (!error.message[0])
          snprintf(error.message, sizeof(error.message),
                   "executor_prefill_failed");
        poison(w, &error);
      }
      finish_job(w, index,
                 rc == LIE_CANCELLED ? LIE_FINISH_CANCEL : LIE_FINISH_BACKEND,
                 error.message);
    } else {
      j->fed += add;
      j->position = (uint32_t)j->fed;
      rc=steering_refresh(j,&error);
      if(rc!=LIE_OK){poison(w,&error);finish_job(w,index,LIE_FINISH_BACKEND,error.message);return true;}
      bool cold =
          !j->capture_checked && j->checkpoint && j->fed == j->checkpoint;
      bool continued = j->next_continued && j->fed == j->next_continued;
      /* Preserve a repeatable input frontier before decode extends the
       * recurrent state beyond it. No rewind or additional prefill. */
      bool prompt = w->options.cache_policy.enabled && j->fed == j->tokens;
      if (continued)
        j->next_continued += lie_cache_continued_step(&w->options.cache_policy);
      if ((w->options.prefix_cache_bytes || w->store) &&
          (cold || continued || prompt) &&
          (!w->options.cache_policy.enabled ||
           j->fed >= w->options.cache_policy.min_tokens)) {
        if (cold)
          j->capture_checked = true;
        lie_store_info store;
        lie_store_snapshot(w->store, &store);
        if (store.pending)
          j->capture_pending = cold ? LIE_CACHE_COLD : LIE_CACHE_CONTINUED;
        else
          rc = cache_step(w, j, false,
                          cold ? LIE_CACHE_COLD : LIE_CACHE_CONTINUED, &error);
        if (rc != LIE_OK) {
          if (rc != LIE_CANCELLED)
            poison(w, &error);
          finish_job(w, index,
                     rc == LIE_CANCELLED ? LIE_FINISH_CANCEL
                                         : LIE_FINISH_BACKEND,
                     error.message);
        }
      }
    }
    return true;
  }
  /* A full cache restore can make a new row decode-ready without a prefill
   * call. Reconsider readiness before sleeping even if no flow signal arrives. */
  return changed;
}
static bool decode_ready(lie_core *w) {
  lie_inference_row rows[LIE_CORE_JOBS] = {0};
  bool forced_rows[LIE_CORE_JOBS] = {0};
  size_t indices[LIE_CORE_JOBS], n = 0;
  lie_core_info wi;
  lie_core_snapshot(w, &wi);
  if (wi.state != LIE_READY)
    return false;
  for (size_t i = 0; i < LIE_CORE_JOBS; ++i) {
    pthread_mutex_lock(&w->gate);
    lie_job *j = w->jobs[i];
    pthread_mutex_unlock(&w->gate);
    if (j && j->sequence && j->fed == j->tokens && !j->capture_pending &&
        !j->finish_pending && steering_boundary(j)>j->position && !atomic_load(&j->cancel) &&
        !atomic_load(&w->stop)) {
      indices[n] = i;
      rows[n] = (lie_inference_row){
          .sequence = j->sequence,
          .flow = j->flow,
          .position = j->position,
          .context = w->options.context,
          .vocab = wi.model.vocab_tokens,
          .step_tokens =
              wi.model.speculative_supported && !j->request.stop_count &&
                      !j->request.generation.logprobs &&
                      !j->request.generation.logit_bias_count
                  ? (j->output_limit - j->info.output_tokens <
                             wi.mtp.max_output_tokens
                         ? j->output_limit - j->info.output_tokens
                         : wi.mtp.max_output_tokens)
                  : 1};
      uint64_t boundary=steering_boundary(j);
      if(boundary-j->position<rows[n].step_tokens)rows[n].step_tokens=(uint32_t)(boundary-j->position);
      if (j->reasoning_close_count && j->reasoning.active &&
          !j->forcing_reasoning) {
        unsigned close_at = j->request.chat.reasoning.budget_tokens -
                            (unsigned)j->reasoning_close_count;
        if (j->info.reasoning_tokens >= close_at) {
          j->forcing_reasoning = true;
          rows[n].step_tokens = 1;
        } else if (rows[n].step_tokens > close_at - j->info.reasoning_tokens)
          rows[n].step_tokens = close_at - j->info.reasoning_tokens;
      }
      /* The close marker may precede a provider-declared answer separator.
       * Complete every accepted ID before resuming speculative decoding. */
      if (j->forcing_reasoning)
        rows[n].step_tokens = 1;
      ++n;
    }
  }
  if (!n)
    return false;
  lie_inference_batch batch = {0};
  lie_error error = {0};
  lie_status rc = lie_inference_prepare(rows, n, wi.model.native_batch_capacity,
                                        &batch, &error);
  for (size_t i = 0; i < n; ++i)
    set_output_blocked(w, w->jobs[indices[i]], rows[i].blocked);
  if (rc == LIE_OK && batch.selected) {
    for (size_t i = 0; i < n && rc == LIE_OK; ++i) {
      if (rows[i].selected) {
        lie_job *j = w->jobs[indices[i]];
        if (j->forcing_reasoning) {
          if (j->reasoning_close_offset >= j->reasoning_close_count) {
            rc = LIE_BACKEND_FAILED;
            snprintf(error.message, sizeof(error.message), "reasoning_close_did_not_close_frame");
          } else
            rc = lie_sequence_force_next_token(j->sequence,
                j->reasoning_close[j->reasoning_close_offset], &error);
          if (rc != LIE_OK) break;
          forced_rows[i] = true;
        }
        if (j->request.generation.logprobs) {
          size_t needed = 0;
          rc = lie_sequence_sampling_logits(j->sequence, j->reporting_logits,
                                            wi.model.vocab_tokens, &needed,
                                            &error);
          if (rc == LIE_OK &&
              (needed != wi.model.vocab_tokens ||
               !lie_logprob_row(j->reporting_logits, needed,
                                j->request.generation.top_logprobs,
                                j->scores + j->info.output_tokens))) {
            rc = LIE_BACKEND_FAILED;
            snprintf(error.message, sizeof(error.message),
                     "invalid_target_reporting_logits");
          }
        }
      }
    }
    bool dispatched=rc==LIE_OK;
    pthread_mutex_lock(&w->gate);
    w->info.executor_phase = LIE_EXECUTOR_DECODE;
    ++w->info.decode_started;
    if (batch.selected > 1) {
      ++w->info.decode_batches;
      w->info.decode_batch_rows += batch.selected;
    } else
      ++w->info.decode_single_calls;
    for (size_t i = 0; i < n; ++i)
      if (rows[i].selected)
        w->jobs[indices[i]]->executing = true;
    if(dispatched){
      lie_scheduler_count(&w->scheduler,&w->scheduler.info.decode_dispatches);
      trace_batch_locked(w,rows,indices,n,LIE_TRACE_DECODE_BEGIN,LIE_OK,0,true);
    }
    pthread_mutex_unlock(&w->gate);
    uint64_t started = 0, ended = 0;
    bool a = clock_ns(&started);
    if (rc == LIE_OK)
      rc = lie_inference_run(&batch, &error);
    bool b = clock_ns(&ended);
    /* A shared call's duration is attributed to every participating row.
     * These per-request durations overlap; never sum them as GPU elapsed. */
    for (size_t i = 0; i < n; ++i)
      if (rows[i].selected) {
        lie_job *j = w->jobs[indices[i]];
        pthread_mutex_lock(&j->gate);
        ++j->info.decode_calls;
        if (!a || !b || ended < started ||
            ended - started > UINT64_MAX - j->info.decode_ns)
          j->info.timing_valid = false;
          else
          j->info.decode_ns += ended - started;
        pthread_mutex_unlock(&j->gate);
      }
    pthread_mutex_lock(&w->gate);
    ++w->info.decode_returned;
    if(dispatched){
      uint64_t tokens=0;bool failed=rc!=LIE_OK;
      for(size_t i=0;i<n;++i)if(rows[i].selected){
        if(rc==LIE_OK&&rows[i].outcome.status==LIE_OK)
          tokens+=rows[i].outcome.result.emitted;
        else failed=true;
      }
      lie_throughput_record(&w->throughput.decode,tokens,
                           a&&b&&ended>=started?ended-started:0,
                           a&&b&&ended>=started,failed);
      if(w->diagnostics.enabled){
        lie_diagnostics_info *d=&w->diagnostics;
        bool valid=a&&b&&ended>=started;
        uint64_t service=lie_diagnostics_service(d);
        for(size_t i=0;i<n;++i)if(rows[i].selected){
          lie_job *j=w->jobs[indices[i]];
          if(j->diagnostic_decode_end){
            if(!valid||started<j->diagnostic_decode_end||service<j->diagnostic_service_end)d->valid=false;
            else {
              lie_diagnostics_add(d,&d->decode_gaps,1);
              lie_diagnostics_add(d,&d->decode_gap_ns,started-j->diagnostic_decode_end);
              lie_diagnostics_add(d,&d->gap_other_service_ns,service-j->diagnostic_service_end);
            }
          }
        }
        lie_throughput_record(&d->decode,tokens,valid?ended-started:0,valid,failed);
        service=lie_diagnostics_service(d);
        for(size_t i=0;i<n;++i)if(rows[i].selected){
          lie_job *j=w->jobs[indices[i]];
          j->diagnostic_decode_end=valid?ended:0;j->diagnostic_service_end=service;
        }
        if(!valid)d->valid=false;
      }
    }
    if(dispatched)trace_batch_locked(w,rows,indices,n,LIE_TRACE_DECODE_END,rc,
                                      a&&b&&ended>=started?ended-started:0,a&&b&&ended>=started);
    w->info.executor_phase = LIE_EXECUTOR_IDLE;
    for (size_t i = 0; i < n; ++i)
      if (rows[i].selected)
        w->jobs[indices[i]]->executing = false;
    pthread_mutex_unlock(&w->gate);
  }
  size_t bytes[LIE_CORE_JOBS] = {0}, original_bytes[LIE_CORE_JOBS] = {0};
  unsigned reasoning_tokens[LIE_CORE_JOBS] = {0};
  size_t answer_bytes[LIE_CORE_JOBS] = {0};
  char original[LIE_CORE_JOBS][LIE_CORE_TOKEN_BYTES];
  for(size_t i=0;w->steering_path&&i<n&&rc==LIE_OK;++i)if(rows[i].selected&&rows[i].outcome.status==LIE_OK){
    lie_job *j=w->jobs[indices[i]];j->position=rows[i].outcome.result.position;
    rc=steering_refresh(j,&error);
  }
  /* Validate all rows before exposing any output from a shared call. */
  for (size_t i = 0; i < n && rc == LIE_OK; ++i)
    if (rows[i].selected && rows[i].outcome.status == LIE_OK &&
        rows[i].outcome.result.emitted) {
      lie_inference_row *r = &rows[i];
      for (size_t t = 0; t < r->burst.emitted && rc == LIE_OK; ++t) {
        size_t part = 0;
        rc = lie_model_token_text(w->model, r->burst.tokens[t],
                                  (char *)r->reservation.data + bytes[i],
                                  r->reservation.capacity - bytes[i], &part,
                                  &error);
        if (rc == LIE_OK && (part > r->reservation.capacity - bytes[i] ||
                             part > LIE_CORE_TOKEN_BYTES)) {
          snprintf(error.message, sizeof(error.message),
                   "invalid_token_text_size");
          rc = LIE_BACKEND_FAILED;
        }
        if (rc == LIE_OK) {
          lie_job *j = w->jobs[indices[i]];
          bool active = j->reasoning.active;
          size_t thought = 0, answer = 0;
          if (!lie_reasoning_feed(
                  &j->reasoning, (char *)r->reservation.data + bytes[i], part,
                  false, NULL, NULL, part + LIE_REASONING_MARKER_BYTES,
                  &thought, &answer))
            abort();
          if (active)
            ++reasoning_tokens[i];
          answer_bytes[i] += answer;
          bytes[i] += part;
        }
      }
    }
  for (size_t i = 0; i < n && rc == LIE_OK; ++i)
    if (rows[i].selected && rows[i].outcome.status == LIE_OK) {
      lie_job *j = w->jobs[indices[i]];
      lie_decode_result *d = &rows[i].outcome.result;
      if (forced_rows[i] &&
          (d->emitted != 1 || d->stop ||
           d->token != j->reasoning_close[j->reasoning_close_offset])) {
        rc = LIE_BACKEND_FAILED;
        snprintf(error.message, sizeof(error.message), "executor_violated_forced_token");
        break;
      }
      if (j->request.eos_policy == LIE_EOS_IGNORE && d->stop) {
        rc = LIE_BACKEND_FAILED;
        snprintf(error.message, sizeof(error.message), "executor_violated_eos_policy");
        break;
      }
      if (j->scores && d->emitted) {
        lie_token_logprobs *score = j->scores + j->info.output_tokens;
        score->reasoning = reasoning_tokens[i] != 0;
        score->token.token = d->token;
        score->token.logprob =
            isfinite(j->reporting_logits[d->token])
                ? j->reporting_logits[d->token] - score->token.logprob
                : -9999.0;
        rc = lie_model_token_text(w->model, d->token, score->token.text,
                                  sizeof(score->token.text),
                                  &score->token.bytes, &error);
        j->score_offsets[j->info.output_tokens] = j->scored_bytes;
        j->scored_bytes += score->token.bytes;
        for (unsigned k = 0; k < score->top_count && rc == LIE_OK; ++k)
          rc = lie_model_token_text(
              w->model, score->top[k].token, score->top[k].text,
              sizeof(score->top[k].text), &score->top[k].bytes, &error);
      }
      original_bytes[i] = bytes[i];
      if (j->request.stop_count && bytes[i])
        memcpy(original[i], rows[i].reservation.data, bytes[i]);
      bool end = d->stop ||
                 j->info.output_tokens + d->emitted >= j->output_limit;
      size_t prefix = bytes[i] - answer_bytes[i], visible = answer_bytes[i];
      if (rc == LIE_OK &&
          !lie_stop_feed(&j->stop, &j->request,
                         (char *)rows[i].reservation.data + prefix, &visible,
                         rows[i].reservation.capacity - prefix,
                         end && !j->reasoning.active)) {
        rc = LIE_BACKEND_FAILED;
        snprintf(error.message, sizeof(error.message), "stop_filter_capacity");
      }
      bytes[i] = prefix + visible;
      answer_bytes[i] = visible;
      if (j->stop.matched)
        d->stop = 1;
    }
  if (rc != LIE_OK) {
    if (!error.message[0])
      snprintf(error.message, sizeof(error.message),
               "executor_dispatch_failed");
    poison(w, &error);
  }
  bool progress = batch.selected > 0;
  for (size_t i = 0; i < n; ++i) {
    lie_inference_row *r = &rows[i];
    lie_job *j = w->jobs[indices[i]];
    if (rc != LIE_OK) {
      publish_outcome(j, LIE_FINISH_BACKEND, error.message);
      if (r->reserved)
        (void)lie_flow_abort(j->flow, r->reservation.ticket,
                             LIE_FINISH_BACKEND);
      finish_job(w, indices[i], LIE_FINISH_BACKEND, error.message);
      progress = true;
      continue;
    }
    if (r->outcome.status == LIE_CANCELLED || atomic_load(&j->cancel)) {
      publish_outcome(j, LIE_FINISH_CANCEL, "cancelled");
      (void)lie_flow_cancel(j->flow);
      if (r->reserved)
        (void)lie_flow_abort(j->flow, r->reservation.ticket, LIE_FINISH_CANCEL);
      finish_job(w, indices[i], LIE_FINISH_CANCEL, "cancelled");
      progress = true;
      continue;
    }
    if (!r->selected)
      continue;
    lie_decode_result d = r->outcome.result;
    j->position = d.position;
    pthread_mutex_lock(&j->gate);
    j->visible_bytes += bytes[i];
    for (size_t t = 0; t < d.emitted; ++t)
      j->output_ids[j->info.output_tokens + t] = r->burst.tokens[t];
    j->info.mtp_drafted += r->burst.drafted;
    j->info.mtp_accepted += r->burst.accepted;
    j->info.output_tokens += d.emitted;
    j->info.reasoning_tokens += reasoning_tokens[i];
    uint64_t loop_before=j->loop_report.episodes,loop_reasoning=0;
    if(j->loop_detector){
      for(size_t t=0;t<r->burst.emitted;++t)
        if(lie_loop_detector_feed(j->loop_detector,r->burst.tokens[t],t<reasoning_tokens[i]))
          loop_reasoning+=t<reasoning_tokens[i];
      (void)lie_loop_detector_snapshot(j->loop_detector,&j->loop_report);
    }
    uint64_t loop_events=j->loop_report.episodes-loop_before;
    bool forced = forced_rows[i];
    if (forced) {
      ++j->reasoning_close_offset;
      ++j->info.forced_reasoning_tokens;
      if (j->reasoning_close_offset == j->reasoning_close_count &&
          !j->reasoning.active)
        j->forcing_reasoning = false;
    }
    j->has_answer |= answer_bytes[i] != 0;
    /* Count only released answer bytes, after reasoning and stop filtering.
     * Use locale-neutral ASCII whitespace; UTF-8 content is not discarded. */
    if(answer_bytes[i]&&!j->answer_non_whitespace){
      const unsigned char *answer = (const unsigned char *)r->reservation.data +
                                    bytes[i] - answer_bytes[i];
      for(size_t k=0;k<answer_bytes[i]&&!j->answer_non_whitespace;++k)
        j->answer_non_whitespace=answer[k]!=' '&&answer[k]!='\t'&&answer[k]!='\r'&&
                                answer[k]!='\n'&&answer[k]!='\v'&&answer[k]!='\f';
    }
    bool end = d.stop || j->info.output_tokens >= j->output_limit;
    bool loop_cancel=loop_events&&j->loop_options.mode==LIE_LOOP_STOP&&!end;
    if(loop_cancel)j->loop_report.stopped=true;
    lie_loop_report loop_report=j->loop_report;
    if (end)
      j->info.finish = d.stop ? LIE_FINISH_STOP : LIE_FINISH_LENGTH;
    pthread_mutex_unlock(&j->gate);
    pthread_mutex_lock(&w->gate);
    w->info.generated_tokens += d.emitted;
    w->info.generated_reasoning_tokens += reasoning_tokens[i];
    w->info.forced_reasoning_tokens += forced;
    w->info.mtp_drafted += r->burst.drafted;
    w->info.mtp_accepted += r->burst.accepted;
    if(j->loop_detector)w->loops.observed_tokens+=d.emitted;
    if(loop_events){
      w->loops.detected_jobs+=loop_before==0;
      w->loops.episodes+=loop_events;w->loops.reasoning_episodes+=loop_reasoning;
      w->loops.answer_episodes+=loop_events-loop_reasoning;
      w->loops.last_job_id=j->trace_id;w->loops.last_mode=j->loop_options.mode;
    }
    if(loop_cancel)++w->loops.stopped_jobs;
    if(loop_report.episodes&&w->loops.last_job_id==j->trace_id)w->loops.last=loop_report;
    pthread_mutex_unlock(&w->gate);
    if (j->text_complete && j->text_offsets && d.emitted) {
      if (!append_text(j,
                       j->request.stop_count
                           ? original[i]
                           : (const char *)r->reservation.data,
                       original_bytes[i])) {
        j->text_lookup = false;
        j->text_complete = false;
      } else
        j->text_offsets[j->position] = j->rendered_bytes;
    }
    if (!loop_cancel && w->options.cache_policy.enabled &&
        (w->options.prefix_cache_bytes || w->store) &&
        j->position >= w->options.cache_policy.min_tokens &&
        j->position != j->last_capture &&
        ((j->next_continued && j->position >= j->next_continued) ||
         (end && w->options.cache_policy.capture_finish))) {
      lie_store_info store;
      lie_store_snapshot(w->store, &store);
      lie_status saved = LIE_OK;
      if (store.pending) {
        j->capture_pending = end ? LIE_CACHE_EVICT : LIE_CACHE_CONTINUED;
        j->finish_pending = end;
      } else
        saved = cache_step(w, j, false,
                           end ? LIE_CACHE_EVICT : LIE_CACHE_CONTINUED, &error);
      uint32_t interval = lie_cache_continued_step(&w->options.cache_policy);
      j->next_continued =
          interval ? ((j->position / interval) + 1) * (size_t)interval : 0;
      if (saved != LIE_OK && saved != LIE_CANCELLED) {
        poison(w, &error);
        publish_outcome(j, LIE_FINISH_BACKEND, error.message);
        (void)lie_flow_abort(j->flow, r->reservation.ticket,
                             LIE_FINISH_BACKEND);
        finish_job(w, indices[i], LIE_FINISH_BACKEND, error.message);
        continue;
      }
    }
    /* The legacy raw flow can close at EOS. Semantic TURN_END additionally
     * waits for finish_job to retire the sequence and cache work. */
    lie_flow_status f = lie_flow_commit(j->flow, r->reservation.ticket,
                                        bytes[i], d.emitted, end);
    if (f != LIE_FLOW_OK && f != LIE_FLOW_CLOSED)
      abort();
    if(loop_cancel){
      atomic_store(&j->cancel,true);
      finish_job(w,indices[i],LIE_FINISH_CANCEL,"generation_loop_detected");
    } else if (f == LIE_FLOW_CLOSED || atomic_load(&j->cancel))
      finish_job(w, indices[i], LIE_FINISH_CANCEL, "cancelled");
    else if (end && !j->finish_pending)
      finish_job(w, indices[i], d.stop ? LIE_FINISH_STOP : LIE_FINISH_LENGTH,
                 NULL);
  }
  return progress;
}
static void *work(void *arg) {
    lie_core *w=arg; lie_error error={0};
    lie_model_options options={LIE_EXECUTOR_ABI,sizeof(options),w->options.context,w->prefill.capacity_tokens,w->options.rope_profile};
    lie_model_info model={0};lie_mtp_info mtp={.abi_version=LIE_MTP_ABI,.struct_bytes=sizeof(mtp)};
    lie_reasoning_format reasoning_format;lie_reasoning_format_init(&reasoning_format);
    lie_vision_info vision={.abi_version=LIE_VISION_ABI,.struct_bytes=sizeof(vision)};
    lie_steering_model_info steering={.abi_version=LIE_STEERING_MODEL_ABI,.struct_bytes=sizeof(steering)};
    steering.bank.abi_version=LIE_STEERING_ABI;steering.bank.struct_bytes=sizeof(steering.bank);
    lie_steering_settings_init(&steering.defaults,false);
    steering.prefix_state_supported=lie_backend_prefix_state_supported()!=0;
    lie_status rc=w->steering_path?
        lie_backend_open_steered(w->path,&options,w->options.max_active,w->mtp_path,w->options.mtp_draft_tokens,w->vision_path,&w->steering_options,&w->model,&error):
        w->mtp_path&&w->vision_path?
        lie_backend_open_mtp_vision(w->path,&options,w->options.max_active,w->mtp_path,w->options.mtp_draft_tokens,w->vision_path,&w->model,&error):
        w->vision_path?lie_backend_open_vision(w->path,&options,w->options.max_active,w->vision_path,&w->model,&error):
        w->mtp_path?lie_backend_open_mtp(w->path,&options,w->options.max_active,w->mtp_path,w->options.mtp_draft_tokens,&w->model,&error):
        lie_backend_open_batch(w->path,&options,w->options.max_active,&w->model,&error);
    if (rc==LIE_OK) rc=lie_model_get_info(w->model,&model,&error);
    if (rc==LIE_OK) {
        lie_preparation_api api={.abi_version=LIE_PREPARATION_ABI,.struct_bytes=sizeof(api),.ready_fd=-1};
        lie_status prepared=lie_model_preparation(w->model,&api,&error);
        if (prepared==LIE_OK) {
            if (api.abi_version!=LIE_PREPARATION_ABI || api.struct_bytes!=sizeof(api) ||
                api.ready_fd<0 || !api.submit || !api.ready || !api.bind || !api.release ||
                !api.progress || !preparation_clock_init(&w->prefill_clock)) {
                rc=LIE_BACKEND_FAILED;
                snprintf(error.message,sizeof(error.message),"invalid preparation capability");
            } else {
                w->preparation=api;
                pthread_mutex_lock(&w->gate);
                w->throughput.prefill.scope=LIE_TIMING_PREPARED_PHASES;
                pthread_mutex_unlock(&w->gate);
            }
        } else if (prepared!=LIE_UNSUPPORTED) rc=prepared;
    }
    if (rc==LIE_OK) {
        lie_error format_error={0};
        lie_status format_rc=lie_model_get_reasoning_format(w->model,&reasoning_format,&format_error);
        if(format_rc==LIE_UNSUPPORTED)lie_reasoning_format_init(&reasoning_format);
        else if(format_rc!=LIE_OK){rc=format_rc;error=format_error;}
        else if(!lie_reasoning_format_valid(&reasoning_format)){
            rc=LIE_BACKEND_FAILED;
            snprintf(error.message,sizeof(error.message),"invalid model reasoning format");
        }
    }
    if (rc==LIE_OK && model.prefill_capacity <
        (w->prefill.capacity_tokens < model.context_tokens ?
         w->prefill.capacity_tokens : model.context_tokens)) {
        rc=LIE_UNSUPPORTED;
        snprintf(error.message,sizeof(error.message),"provider did not reserve the requested prefill capacity");
    }
    if (rc==LIE_OK) publish_attention_dispatch(w);
    if(rc==LIE_OK&&w->steering_path){
        rc=lie_model_steering_info(w->model,&steering,&error);
        uint64_t elements=(uint64_t)steering.bank.layers*steering.bank.width;
        if(rc==LIE_OK&&(steering.abi_version!=LIE_STEERING_MODEL_ABI||steering.struct_bytes!=sizeof(steering)||
           !steering.admitted||steering.bank.abi_version!=LIE_STEERING_ABI||steering.bank.struct_bytes!=sizeof(steering.bank)||
           !elements||elements>UINT64_MAX/4||steering.bank.bytes!=elements*4||
           steering.bank.bytes>w->steering_options.vector_budget_bytes||
           steering.defaults.abi_version!=LIE_STEERING_POLICY_ABI||steering.defaults.struct_bytes!=sizeof(steering.defaults)||
           steering.defaults.ffn!=w->steering_options.defaults.ffn||steering.defaults.attention!=w->steering_options.defaults.attention)){
            rc=LIE_BACKEND_FAILED;snprintf(error.message,sizeof(error.message),"invalid admitted steering capabilities");}
    }
    if(rc==LIE_OK&&w->steering_path&&(w->options.prefix_cache_bytes||w->options.ssd.directory)&&!steering.prefix_state_supported){
        rc=LIE_UNSUPPORTED;snprintf(error.message,sizeof(error.message),"admitted steering model has no complete prefix-state support; rebuild with state access or explicitly disable prefix caches");
    }
    if(rc==LIE_OK&&w->mtp_path){
        rc=lie_model_mtp_info(w->model,&mtp,&error);
        if(rc==LIE_OK&&(!model.speculative_supported||mtp.abi_version!=LIE_MTP_ABI||mtp.struct_bytes!=sizeof(mtp)||
           !mtp.max_draft_tokens||!mtp.max_output_tokens||mtp.max_output_tokens>LIE_MTP_MAX_OUTPUT)){
            rc=LIE_BACKEND_FAILED;snprintf(error.message,sizeof(error.message),"invalid admitted MTP capabilities");}
    }
    if(rc==LIE_OK&&w->vision_path){
        rc=lie_model_vision_info(w->model,&vision,&error);
        if(rc==LIE_OK&&(vision.abi_version!=LIE_VISION_ABI||vision.struct_bytes!=sizeof(vision)||
           !vision.max_images||vision.max_images>LIE_VISION_MAX_IMAGES||!vision.max_pixels||
           vision.max_pixels>LIE_VISION_MAX_PIXELS||!vision.max_encoded_bytes||
           vision.max_encoded_bytes>LIE_VISION_MAX_BYTES||!(vision.format_mask&6u))){
            rc=LIE_BACKEND_FAILED;snprintf(error.message,sizeof(error.message),"invalid admitted vision capabilities");}
    }
    if(rc==LIE_OK&&w->vision_path&&(w->options.prefix_cache_bytes||w->options.ssd.directory)&&!vision.prefix_state_supported){
        rc=LIE_UNSUPPORTED;snprintf(error.message,sizeof(error.message),"admitted vision model has no complete prefix-state support (semantic prefix state); rebuild with image state access or explicitly disable prefix caches");
    }
    if(rc==LIE_OK&&(w->options.prefix_cache_bytes||w->options.ssd.directory)&&!lie_backend_prefix_state_supported()){
        rc=LIE_UNSUPPORTED;snprintf(error.message,sizeof(error.message),"provider has no component-state support; rebuild with state access or explicitly disable prefix caches");
    }
    if(rc==LIE_OK&&w->mtp_path&&(w->options.prefix_cache_bytes||w->options.ssd.directory)&&!mtp.prefix_state_supported){
        rc=LIE_UNSUPPORTED;snprintf(error.message,sizeof(error.message),"admitted MTP model has no complete prefix-state support; rebuild with predictor state access or explicitly disable prefix caches");
    }
    if(rc==LIE_OK&&w->options.ssd.directory){
        lie_state_identity identity;uint64_t domain=0;
        rc=lie_model_state_identity(w->model,&identity,&domain,&error);
        if(rc==LIE_OK&&!atomic_load(&w->stop))rc=lie_store_open(&w->options.ssd,&identity,domain,&w->store,&error);
    }
    lie_store_info initial_store;lie_store_snapshot(w->store,&initial_store);
    pthread_mutex_lock(&w->gate);
    w->info.model=model;w->info.mtp=mtp;w->info.vision=vision;
    w->reasoning_format=reasoning_format;
    w->steering_info=steering;
    w->info.ssd=initial_store;
    w->info.state=atomic_load(&w->stop)?LIE_STOPPING:rc==LIE_OK?LIE_READY:LIE_FAILED;
    if (rc!=LIE_OK) snprintf(w->info.error,sizeof(w->info.error),"%s",error.message);
    pthread_mutex_unlock(&w->gate); signal_fd(w->notice);
    for (;;) {
        pthread_mutex_lock(&w->gate);
        bool profile=w->diagnostics.enabled;
        uint64_t profile_revision=w->diagnostics_revision;
        uint64_t turn_start=0,service_before=0;
        bool turn_clock=profile&&clock_ns(&turn_start);
        if(profile)service_before=lie_diagnostics_service(&w->diagnostics);
        lie_schedule_mode mode=w->scheduler.info.mode;
        lie_scheduler_count(&w->scheduler,&w->scheduler.info.turns);
        pthread_mutex_unlock(&w->gate);
        bool progress=ssd_collect(w); size_t present=0;
        if (w->preparation.progress) {
            lie_error prep_error={0};
            lie_status prep_rc=w->preparation.progress(w->model,&w->preparation_outstanding,&prep_error);
            if (prep_rc!=LIE_OK) poison(w,&prep_error);
            if(w->preparation.snapshot){
                lie_preparation_info info;lie_preparation_info_init(&info);
                prep_rc=w->preparation.snapshot(w->model,&info,&prep_error);
                if(prep_rc!=LIE_OK||info.abi_version!=LIE_PREPARATION_INFO_ABI||info.struct_bytes!=sizeof(info)){
                    if(!prep_error.message[0])snprintf(prep_error.message,sizeof(prep_error.message),"invalid preparation accounting snapshot");
                    poison(w,&prep_error);
                }else{
                    pthread_mutex_lock(&w->gate);w->preparation_info=info;pthread_mutex_unlock(&w->gate);
                }
            }
        }
        if(mode==LIE_SCHEDULE_SWEEP){
            /* Preserve the original live slot sweep for a matched control. */
            for(size_t i=0;i<LIE_CORE_JOBS;++i){
                pthread_mutex_lock(&w->gate);bool has=w->jobs[i]!=NULL;pthread_mutex_unlock(&w->gate);
                if(!has)continue;
                ++present;
                if(!step(w,i))continue;
                progress=true;
                pthread_mutex_lock(&w->gate);
                lie_scheduler_count(&w->scheduler,&w->scheduler.info.owner_actions);
                pthread_mutex_unlock(&w->gate);
            }
            progress=decode_ready(w)||progress;
        }else{
            progress=decode_ready(w)||progress;
            uint32_t candidates=0,queued=0;unsigned oldest=LIE_CORE_JOBS;
            uint64_t oldest_id=UINT64_MAX;
            pthread_mutex_lock(&w->gate);
            for(size_t i=0;i<LIE_CORE_JOBS;++i)if(w->jobs[i]){
                ++present;
                if(w->jobs[i]->sequence)candidates|=UINT32_C(1)<<i;
                else {
                    queued|=UINT32_C(1)<<i;
                    if(w->jobs[i]->trace_id<oldest_id){oldest_id=w->jobs[i]->trace_id;oldest=(unsigned)i;}
                }
            }
            bool retire=atomic_load(&w->stop)||w->info.state==LIE_FAILED;
            bool admit=w->info.active<w->options.max_active;
            pthread_mutex_unlock(&w->gate);
            if(retire){candidates|=queued;oldest=LIE_CORE_JOBS;}
            else if(admit&&oldest<LIE_CORE_JOBS)candidates|=UINT32_C(1)<<oldest;
            else oldest=LIE_CORE_JOBS;
            while(candidates){
                /* Admission stays FIFO; rotate already active work. This
                 * prevents slot reuse/cursor state from reversing C1 queues. */
                unsigned index=oldest<LIE_CORE_JOBS?oldest:lie_scheduler_pick(candidates,w->scheduler.cursor);
                oldest=LIE_CORE_JOBS;
                candidates&=~(UINT32_C(1)<<index);
                if(!step(w,index))continue;
                progress=true;
                pthread_mutex_lock(&w->gate);
                lie_scheduler_count(&w->scheduler,&w->scheduler.info.owner_actions);
                w->scheduler.cursor=(index+1)%LIE_CORE_JOBS;
                pthread_mutex_unlock(&w->gate);
                break;
            }
        }
        lie_store_info store;lie_store_snapshot(w->store,&store);
        pthread_mutex_lock(&w->gate);w->info.ssd=store;w->info.cache=w->cache.info;pthread_mutex_unlock(&w->gate);
        if(profile){
            uint64_t end=0;bool valid=clock_ns(&end)&&turn_clock&&end>=turn_start;
            pthread_mutex_lock(&w->gate);
            if(w->diagnostics.enabled&&profile_revision==w->diagnostics_revision)
                lie_diagnostics_turn(&w->diagnostics,valid?end-turn_start:0,service_before,valid);
            pthread_mutex_unlock(&w->gate);
        }
        if (atomic_load(&w->stop) && !present && !store.pending && !w->preparation_outstanding) break;
        if (progress) continue;
        struct pollfd fds[LIE_CORE_JOBS+3]; size_t count=1;
        fds[0]=(struct pollfd){w->wake,POLLIN,0};
        if(w->store)fds[count++]=(struct pollfd){lie_store_fd(w->store),POLLIN,0};
        if(w->preparation.progress)fds[count++]=(struct pollfd){w->preparation.ready_fd,POLLIN,0};
        pthread_mutex_lock(&w->gate);
        bool poll_active=w->info.active||w->info.queued;
        for (size_t i=0;i<LIE_CORE_JOBS;++i) if (w->jobs[i]) {
            fds[count++]=(struct pollfd){lie_flow_fd(w->jobs[i]->flow,LIE_FLOW_WORK_READY),POLLIN,0};
        }
        pthread_mutex_unlock(&w->gate);
        uint64_t poll_start=0,poll_end=0;bool poll_clock=profile&&clock_ns(&poll_start);
        int result; do { result=poll(fds,count,-1); } while (result<0 && errno==EINTR);
        if(profile){bool valid=clock_ns(&poll_end)&&poll_clock&&poll_end>=poll_start;
            pthread_mutex_lock(&w->gate);
            if(w->diagnostics.enabled&&profile_revision==w->diagnostics_revision){
                if(valid)lie_diagnostics_add(&w->diagnostics,poll_active?&w->diagnostics.poll_active_ns:&w->diagnostics.poll_idle_ns,poll_end-poll_start);
                else w->diagnostics.valid=false;
            }
            pthread_mutex_unlock(&w->gate);
        }
        if (result<0) abort();
        for (size_t i=0;i<count;++i) if ((fds[i].revents&POLLIN)&&fds[i].fd!=lie_store_fd(w->store)&&
            (!w->preparation.progress||fds[i].fd!=w->preparation.ready_fd)) drain_fd(fds[i].fd);
    }
    /* Drain the bounded independent writer before reporting STOPPED. */
    lie_store_close(&w->store);
    lie_prefix_cache_clear(&w->cache);
    if (w->model) (void)lie_model_close(&w->model,&error);
    pthread_mutex_lock(&w->gate); w->info.cache=w->cache.info;w->info.state=LIE_STOPPED; pthread_mutex_unlock(&w->gate);
    signal_fd(w->notice); return NULL;
}
void lie_core_options_init(lie_core_options *o){
    if(o){*o=(lie_core_options){.context=4096,.chunk=LIE_PREFILL_DEFAULT_CHUNK,.max_active=1,.mtp_draft_tokens=0,.prefix_cache_bytes=LIE_PREFIX_CACHE_DEFAULT_BYTES};
        lie_cache_policy_init(&o->cache_policy);o->cache_policy.enabled=LIE_DS4_CACHE_POLICY!=0;}
}
void lie_generation_policy_init(lie_generation_policy *p) {
  if (p)
    *p = (lie_generation_policy){
        LIE_GENERATION_POLICY_ABI,
        sizeof(*p),
        LIE_CORE_DEFAULT_OUTPUT,
        {lie_backend_is_synthetic() ? LIE_THINKING_OFF : LIE_THINKING_ON,
         LIE_REASONING_XHIGH, 0, 0, 0}, {0}, 0, 0};
}
void lie_job_completion_info_init(lie_job_completion_info *i){
  if(i)*i=(lie_job_completion_info){.abi_version=LIE_COMPLETION_ABI,
    .struct_bytes=sizeof(*i),.terminal_token=-1};
}
void lie_completion_info_init(lie_completion_info *i){
  if(i){*i=(lie_completion_info){.abi_version=LIE_COMPLETION_ABI,.struct_bytes=sizeof(*i)};
    lie_job_completion_info_init(&i->last);}
}
lie_status lie_job_completion_snapshot(lie_job *j,lie_job_completion_info *out,lie_error *e){
  if(!j||!out||out->abi_version!=LIE_COMPLETION_ABI||out->struct_bytes!=sizeof(*out)){
    if(e)snprintf(e->message,sizeof(e->message),"invalid completion snapshot");
    return LIE_INVALID;
  }
  pthread_mutex_lock(&j->gate);*out=j->completion;pthread_mutex_unlock(&j->gate);return LIE_OK;
}
lie_status lie_core_completion_snapshot(lie_core *w,lie_completion_info *out,lie_error *e){
  if(!w||!out||out->abi_version!=LIE_COMPLETION_ABI||out->struct_bytes!=sizeof(*out)){
    if(e)snprintf(e->message,sizeof(e->message),"invalid completion snapshot");
    return LIE_INVALID;
  }
  pthread_mutex_lock(&w->gate);*out=w->completions;pthread_mutex_unlock(&w->gate);return LIE_OK;
}
lie_status lie_core_set_loop_policy(lie_core *w,const lie_loop_options *o,lie_error *e){
  if(!w||!lie_loop_options_valid(o)){
    if(e)snprintf(e->message,sizeof(e->message),"invalid token loop policy");
    return LIE_INVALID;
  }
  pthread_mutex_lock(&w->gate);
  lie_status rc=atomic_load(&w->stop)?LIE_CANCELLED:w->info.state==LIE_FAILED?LIE_BACKEND_FAILED:LIE_OK;
  if(rc==LIE_OK)w->loops.policy=*o;
  pthread_mutex_unlock(&w->gate);return rc;
}
lie_status lie_core_loop_snapshot(lie_core *w,lie_loop_info *out,lie_error *e){
  if(!w||!out||out->abi_version!=LIE_TOKEN_LOOP_ABI||out->struct_bytes!=sizeof(*out)){
    if(e)snprintf(e->message,sizeof(e->message),"invalid token loop snapshot");
    return LIE_INVALID;
  }
  pthread_mutex_lock(&w->gate);*out=w->loops;pthread_mutex_unlock(&w->gate);return LIE_OK;
}
lie_status lie_job_loop_snapshot(lie_job *j,lie_loop_report *out,lie_error *e){
  if(!j||!out||out->abi_version!=LIE_TOKEN_LOOP_ABI||out->struct_bytes!=sizeof(*out)){
    if(e)snprintf(e->message,sizeof(e->message),"invalid job token loop snapshot");
    return LIE_INVALID;
  }
  pthread_mutex_lock(&j->gate);*out=j->loop_report;pthread_mutex_unlock(&j->gate);return LIE_OK;
}
lie_status lie_core_set_generation_policy(lie_core *w,
                                          const lie_generation_policy *p,
                                          lie_error *e) {
  if (!w || !p || p->abi_version != LIE_GENERATION_POLICY_ABI ||
      p->struct_bytes != sizeof(*p) || !p->max_output_tokens ||
      p->max_output_tokens > LIE_CORE_MAX_OUTPUT ||
      !lie_penalty_options_valid(&p->penalties) ||
      !isfinite(p->frequency_penalty) || fabs(p->frequency_penalty)>2 ||
      !isfinite(p->presence_penalty) || fabs(p->presence_penalty)>2 ||
      (p->reasoning.mode != LIE_THINKING_ON &&
       p->reasoning.mode != LIE_THINKING_OFF) ||
      p->reasoning.effort > LIE_REASONING_XHIGH ||
      p->reasoning.discard_history > 1 || p->reasoning.budget_set > 1 ||
      p->reasoning.budget_tokens >= p->max_output_tokens ||
      (p->reasoning.mode == LIE_THINKING_OFF && p->reasoning.budget_tokens)) {
    if (e)
      snprintf(e->message, sizeof(e->message), "invalid generation policy");
    return LIE_INVALID;
  }
  pthread_mutex_lock(&w->gate);
  lie_status rc = atomic_load(&w->stop)         ? LIE_CANCELLED
                  : w->info.state == LIE_FAILED ? LIE_BACKEND_FAILED
                                                : LIE_OK;
  if (rc == LIE_OK)
    w->generation_policy = *p;
  pthread_mutex_unlock(&w->gate);
  return rc;
}
lie_status lie_core_generation_policy_snapshot(lie_core *w,
                                               lie_generation_policy *p,
                                               lie_error *e) {
  if (!w || !p || p->abi_version != LIE_GENERATION_POLICY_ABI ||
      p->struct_bytes != sizeof(*p)) {
    if (e)
      snprintf(e->message, sizeof(e->message),
               "invalid generation policy snapshot");
    return LIE_INVALID;
  }
  pthread_mutex_lock(&w->gate);
  *p = w->generation_policy;
  pthread_mutex_unlock(&w->gate);
  return LIE_OK;
}
void lie_prefill_options_init(lie_prefill_options *o){
    if(o)*o=(lie_prefill_options){.abi_version=LIE_PREFILL_ABI,.struct_bytes=sizeof(*o)};
}
void lie_prefill_info_init(lie_prefill_info *o){
    if(o)*o=(lie_prefill_info){.abi_version=LIE_PREFILL_ABI,.struct_bytes=sizeof(*o)};
}
lie_status lie_core_set_schedule_mode(lie_core *w,lie_schedule_mode mode,lie_error *e){
    if(!w||(mode!=LIE_SCHEDULE_FAIR&&mode!=LIE_SCHEDULE_SWEEP))return LIE_INVALID;
    pthread_mutex_lock(&w->gate);
    lie_status rc=atomic_load(&w->stop)?LIE_CANCELLED:w->info.state==LIE_FAILED?LIE_BACKEND_FAILED:LIE_OK;
    if(rc==LIE_OK&&mode!=w->scheduler.info.mode){
        if(w->scheduler.info.revision==UINT64_MAX)rc=LIE_RESOURCE_LIMIT;
        else {w->scheduler.info.mode=mode;++w->scheduler.info.revision;}
    }
    pthread_mutex_unlock(&w->gate);
    if(rc==LIE_OK)signal_fd(w->wake);
    else if(e)snprintf(e->message,sizeof(e->message),"schedule mode change refused");
    return rc;
}
lie_status lie_core_schedule_snapshot(lie_core *w,lie_schedule_info *out,lie_error *e){
    if(!w||!out||out->abi_version!=LIE_SCHEDULER_ABI||out->struct_bytes!=sizeof(*out)){
        if(e)snprintf(e->message,sizeof(e->message),"invalid scheduling snapshot");
        return LIE_INVALID;
    }
    pthread_mutex_lock(&w->gate);*out=w->scheduler.info;pthread_mutex_unlock(&w->gate);return LIE_OK;
}
lie_status lie_core_throughput_snapshot(lie_core *w,lie_throughput_info *out,lie_error *e){
    if(!w||!out||out->abi_version!=LIE_THROUGHPUT_ABI||out->struct_bytes!=sizeof(*out)){
        if(e)snprintf(e->message,sizeof(e->message),"invalid throughput snapshot");
        return LIE_INVALID;
    }
    pthread_mutex_lock(&w->gate);*out=w->throughput;pthread_mutex_unlock(&w->gate);
    return LIE_OK;
}
lie_status lie_core_preparation_snapshot(lie_core *w,lie_preparation_info *out,lie_error *e){
    if(!w||!out||out->abi_version!=LIE_PREPARATION_INFO_ABI||out->struct_bytes!=sizeof(*out)){
        if(e)snprintf(e->message,sizeof(e->message),"invalid preparation snapshot");
        return LIE_INVALID;
    }
    pthread_mutex_lock(&w->gate);*out=w->preparation_info;pthread_mutex_unlock(&w->gate);
    return LIE_OK;
}
lie_status lie_core_trace_enable(lie_core *w,bool enabled,lie_error *e){
    if(!w)return LIE_INVALID;
    pthread_mutex_lock(&w->gate);w->scheduler.info.trace_enabled=enabled;pthread_mutex_unlock(&w->gate);
    if(e)e->message[0]=0;
    return LIE_OK;
}
lie_status lie_core_diagnostics_enable(lie_core *w,bool enabled,lie_error *e){
    if(!w)return LIE_INVALID;
    pthread_mutex_lock(&w->gate);
    lie_status rc=atomic_load(&w->stop)?LIE_CANCELLED:w->info.state==LIE_FAILED?LIE_BACKEND_FAILED:
        w->info.active||w->info.queued||w->preparing?LIE_RESOURCE_LIMIT:LIE_OK;
    if(rc==LIE_OK&&w->diagnostics.enabled!=enabled){
        if(w->diagnostics_revision==UINT64_MAX)rc=LIE_RESOURCE_LIMIT;
        else {w->diagnostics.enabled=enabled;++w->diagnostics_revision;}
    }
    pthread_mutex_unlock(&w->gate);
    if(rc==LIE_OK)signal_fd(w->wake);
    else if(e)snprintf(e->message,sizeof(e->message),"diagnostic mode requires no admitted jobs");
    return rc;
}
lie_status lie_core_diagnostics_snapshot(lie_core *w,lie_diagnostics_info *out,lie_error *e){
    if(!w||!out||out->abi_version!=LIE_DIAGNOSTICS_ABI||out->struct_bytes!=sizeof(*out)){
        if(e)snprintf(e->message,sizeof(e->message),"invalid diagnostic snapshot");
        return LIE_INVALID;
    }
    pthread_mutex_lock(&w->gate);*out=w->diagnostics;pthread_mutex_unlock(&w->gate);return LIE_OK;
}
int lie_core_trace_next(lie_core *w,lie_schedule_event *out){
    if(!w)return -1;
    pthread_mutex_lock(&w->gate);int rc=lie_scheduler_next(&w->scheduler,out);pthread_mutex_unlock(&w->gate);return rc;
}
lie_status lie_core_set_prefill_chunk(lie_core *w,uint32_t tokens,lie_error *e){
    if(!w||!tokens||tokens>LIE_PREFILL_MAX_CHUNK){
        if(e)snprintf(e->message,sizeof(e->message),"invalid prefill chunk");
        return LIE_INVALID;
    }
    pthread_mutex_lock(&w->gate);
    lie_status rc=LIE_OK;bool changed=false;
    if(w->info.state==LIE_FAILED)rc=LIE_BACKEND_FAILED;
    else if(atomic_load(&w->stop)||w->info.state==LIE_STOPPING||w->info.state==LIE_STOPPED)rc=LIE_CANCELLED;
    else if(w->info.state!=LIE_READY)rc=LIE_UNSUPPORTED;
    else if(tokens>w->prefill.capacity_tokens)rc=LIE_RESOURCE_LIMIT;
    else if(tokens!=w->prefill.chunk_tokens){
        if(w->prefill.revision==UINT64_MAX)rc=LIE_RESOURCE_LIMIT;
        else {w->prefill.chunk_tokens=tokens;++w->prefill.revision;changed=true;}
    }
    pthread_mutex_unlock(&w->gate);
    if(rc!=LIE_OK&&e)snprintf(e->message,sizeof(e->message),"%s",
        rc==LIE_RESOURCE_LIMIT?"prefill chunk exceeds reserved capacity or revision budget":"core is not ready for a prefill change");
    if(changed)signal_fd(w->notice);
    return rc;
}
lie_status lie_core_prefill_snapshot(lie_core *w,lie_prefill_info *out,lie_error *e){
    if(!w||!out||out->abi_version!=LIE_PREFILL_ABI||out->struct_bytes!=sizeof(*out)){
        if(e)snprintf(e->message,sizeof(e->message),"invalid core prefill snapshot");
        return LIE_INVALID;
    }
    pthread_mutex_lock(&w->gate);*out=w->prefill;pthread_mutex_unlock(&w->gate);
    return LIE_OK;
}
lie_status lie_job_prefill_snapshot(lie_job *j,lie_prefill_info *out,lie_error *e){
    if(!j||!out||out->abi_version!=LIE_PREFILL_ABI||out->struct_bytes!=sizeof(*out)){
        if(e)snprintf(e->message,sizeof(e->message),"invalid job prefill snapshot");
        return LIE_INVALID;
    }
    *out=j->prefill;return LIE_OK;
}
lie_core *lie_core_create_prefill(const lie_core_options *o,const lie_prefill_options *prefill,
                                  const lie_steering_model_options *steering) {
    if(prefill&&(prefill->abi_version!=LIE_PREFILL_ABI||prefill->struct_bytes!=sizeof(*prefill)))return NULL;
    const uint32_t capacity=prefill&&prefill->capacity_tokens?prefill->capacity_tokens:o?o->chunk:0;
    if(!capacity||capacity>LIE_PREFILL_MAX_CHUNK)return NULL;
    if (!o || !o->model_path || !*o->model_path || o->context<128 || o->context>LIE_CORE_MAX_CONTEXT ||
        !o->chunk || o->chunk>capacity || !o->max_active || o->max_active>LIE_DECODE_MAX_ROWS ||
        !lie_rope_profile_name(o->rope_profile)) return NULL;
    if(!LIE_DS4_CACHE_POLICY&&o->cache_policy.enabled)return NULL;
    /* Prefix support is model-specific and checked after capability admission.
     * A provider without predictor state may run only with caches disabled. */
    if(o->mtp_draft_tokens&&!o->mtp_model_path)return NULL;
    if(o->mtp_model_path&&(!LIE_MTP||!*o->mtp_model_path||
       o->mtp_draft_tokens>LIE_MTP_MAX_DRAFT))return NULL;
    if(o->vision_model_path&&(!LIE_VISION||!*o->vision_model_path))return NULL;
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
    w->info.rope_profile=o->rope_profile;
    w->wake=w->notice=-1; w->options=*o; w->path=strdup(o->model_path);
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
        if(!w->ssd_path||*w->ssd_path!='/'||o->ssd.quota_bytes<4096||o->ssd.staging_bytes<32768||
           o->ssd.quota_bytes>INT64_MAX||o->ssd.staging_bytes>SIZE_MAX)goto fail;
    }else if(o->ssd.quota_bytes||o->ssd.staging_bytes)goto fail;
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
lie_status lie_core_steering_snapshot(lie_core *w,lie_steering_model_info *out,lie_error *e){
    if(!w||!out||out->abi_version!=LIE_STEERING_MODEL_ABI||out->struct_bytes!=sizeof(*out)){
        if(e)snprintf(e->message,sizeof(e->message),"invalid core steering snapshot");
        return LIE_INVALID;
    }
    pthread_mutex_lock(&w->gate);
    lie_status rc=w->info.state==LIE_READY?LIE_OK:
        w->info.state==LIE_FAILED?LIE_BACKEND_FAILED:LIE_UNSUPPORTED;
    if(rc==LIE_OK)*out=w->steering_info;
    else if(e)snprintf(e->message,sizeof(e->message),"%s",w->info.error[0]?w->info.error:"core steering admission is not READY");
    pthread_mutex_unlock(&w->gate);return rc;
}
void lie_core_stop(lie_core *w) {
    atomic_store(&w->stop,true);
    pthread_mutex_lock(&w->gate);
    if (w->info.state!=LIE_STOPPED) w->info.state=LIE_STOPPING;
    pthread_mutex_unlock(&w->gate); signal_fd(w->wake);
}
void lie_core_destroy(lie_core *w) {
    lie_core_info info; lie_core_snapshot(w,&info); if (info.state!=LIE_STOPPED) abort();
    pthread_join(w->thread,NULL); close(w->wake); close(w->notice);
    pthread_mutex_destroy(&w->gate);free(w->steering_path);free(w->vision_path);free(w->mtp_path);free(w->ssd_path); free(w->path); free(w);
}
int lie_core_fd(lie_core *w) { return w->notice; }
void lie_core_drain(lie_core *w) { drain_fd(w->notice); }
int lie_core_submit_steering(lie_core *w, const lie_core_request *request,
                            const lie_steering_schedule *schedule,lie_job **out) {
  if (!w || !request || !out || *out ||
      request->abi_version != LIE_CORE_REQUEST_ABI ||
      request->struct_bytes != sizeof(*request))
    return 3;
  if(schedule){
    if(!w->steering_path||schedule->abi_version!=LIE_STEERING_SCHEDULE_ABI||
       schedule->struct_bytes!=sizeof(*schedule)||!schedule->count||schedule->count>LIE_STEERING_SCHEDULE_MAX||!schedule->steps)return 3;
    for(size_t i=0;i<schedule->count;++i)
      if(!steering_settings_valid(&schedule->steps[i].settings)||schedule->steps[i].position>=w->options.context||
         (i&&schedule->steps[i-1].position>=schedule->steps[i].position))return 3;
  }
  pthread_mutex_lock(&w->gate);
  int result = w->info.state != LIE_READY || atomic_load(&w->stop) ? 1
               : w->info.active + w->info.queued + w->preparing >= LIE_CORE_JOBS
                   ? 2
                   : 0;
  if (!result && request->image_count &&
      (!w->vision_path || request->image_count > w->info.vision.max_images))
    result = 3;
  lie_generation_policy policy = w->generation_policy;
  lie_reasoning_format reasoning_format = w->reasoning_format;
  lie_loop_options loop_options=w->loops.policy;
  if (!result && request->max_tokens > policy.max_output_tokens)
    result = 3;
  if (!result)
    ++w->preparing;
  pthread_mutex_unlock(&w->gate);
  if (result)
    return result;
  lie_job *j = calloc(1, sizeof(*j));
  lie_flow_options options = {
      LIE_OUTPUT_SLOTS,
      LIE_CORE_TOKEN_BYTES * (w->mtp_path ? w->info.mtp.max_output_tokens : 1) +
          (request->stop_count ? LIE_STOP_BYTES : 0),
      131072};
  if (!j ||
      !lie_core_input_copy_sized(request, &j->request, &j->request_storage,
                                 &j->request_bytes))
    goto prepare_failed;
  if (!lie_penalty_options_resolve(&policy.penalties, &request->generation.penalties,
                                   &j->request.generation.penalties)) goto prepare_failed;
  if (!(request->generation.penalties.set & LIE_PENALTY_FREQUENCY) &&
      request->generation.frequency_penalty == 0)
    j->request.generation.frequency_penalty = policy.frequency_penalty;
  if (!(request->generation.penalties.set & LIE_PENALTY_PRESENCE) &&
      request->generation.presence_penalty == 0)
    j->request.generation.presence_penalty = policy.presence_penalty;
  /* Effective fields travel through the executor independently of HTTP. */
  j->request.generation.penalties.set |= LIE_PENALTY_FIELDS;
  j->loop_options=loop_options;lie_loop_report_init(&j->loop_report);
  lie_job_completion_info_init(&j->completion);
  if(loop_options.mode!=LIE_LOOP_OFF&&!(j->loop_detector=lie_loop_detector_create(&loop_options)))
    goto prepare_failed;
  if(schedule){
    j->schedule=calloc(1,sizeof(*j->schedule));if(!j->schedule)goto prepare_failed;
    j->schedule->abi_version=LIE_STEERING_SCHEDULE_ABI;j->schedule->struct_bytes=sizeof(*j->schedule);
    j->schedule->count=schedule->count;
    for(size_t i=0;i<schedule->count;++i){j->schedule->steps[i]=schedule->steps[i];
      if(j->schedule->steps[i].settings.ffn==0)j->schedule->steps[i].settings.ffn=0;
      if(j->schedule->steps[i].settings.attention==0)j->schedule->steps[i].settings.attention=0;
    }
  }
  if (j->request.kind == LIE_INPUT_MESSAGES) {
    if (j->request.chat.reasoning.mode == LIE_THINKING_DEFAULT) {
      j->request.chat.reasoning.mode = policy.reasoning.mode;
      if (!j->request.chat.reasoning.discard_history)
        j->request.chat.reasoning.discard_history =
            policy.reasoning.discard_history;
    }
    if (j->request.chat.reasoning.effort == LIE_REASONING_DEFAULT)
      j->request.chat.reasoning.effort = policy.reasoning.effort;
    if (j->request.chat.reasoning.mode == LIE_THINKING_ON &&
        !j->request.chat.reasoning.budget_set &&
        !j->request.chat.reasoning.budget_tokens){
      j->request.chat.reasoning.budget_tokens = policy.reasoning.budget_tokens;
      j->reasoning_budget_inherited=policy.reasoning.budget_tokens!=0;
    }
    j->request.chat.reasoning.budget_set = 1;
    if (j->request.chat.reasoning.budget_tokens &&
        j->request.chat.reasoning.mode != LIE_THINKING_ON)
      goto prepare_failed;
  }
  j->reasoning_format = reasoning_format;
  if (!lie_reasoning_decoder_init_format(
      &j->reasoning, j->request.kind == LIE_INPUT_MESSAGES &&
                         j->request.chat.reasoning.mode == LIE_THINKING_ON,
      &j->reasoning_format)) goto prepare_failed;
  j->thinking_started=j->reasoning.active;
  j->automatic_output = !j->request.max_tokens;
  if (j->automatic_output)
    j->request.max_tokens = w->options.context - 1 < policy.max_output_tokens
                                ? w->options.context - 1
                                : policy.max_output_tokens;
  j->output_limit = j->request.max_tokens;
  if (
      !(j->output_ids =
            calloc(j->request.max_tokens, sizeof(*j->output_ids))) ||
      (j->request.generation.logprobs &&
       (!(j->scores = calloc(j->request.max_tokens, sizeof(*j->scores))) ||
        !(j->score_offsets =
              calloc(j->request.max_tokens, sizeof(*j->score_offsets))))) ||
      lie_flow_create(&options, &j->flow) != LIE_FLOW_OK)
    goto prepare_failed;
  if (pthread_mutex_init(&j->gate, NULL))
    goto prepare_failed;
  atomic_init(&j->refs, 2);
  atomic_init(&j->cancel, false);
  atomic_init(&j->semantic_active, false);
  atomic_init(&j->semantic_done, false);
  j->owner = w;
  j->steering.abi_version=LIE_JOB_STEERING_ABI;
  j->steering.struct_bytes=sizeof(j->steering);
  static atomic_uint_fast64_t output_serial = 1;
  j->trace_id=(uint64_t)atomic_fetch_add(&output_serial,1);
  snprintf(j->output_identity, sizeof(j->output_identity), "lie-%s-%llu",
           w->output_namespace,
           (unsigned long long)j->trace_id);
  j->info.timing_valid = true;
  j->info.max_decode_output_tokens =
      w->mtp_path && !request->stop_count && !request->generation.logprobs &&
              !request->generation.logit_bias_count
          ? w->info.mtp.max_output_tokens
          : 1;
  (void)lie_flow_request(j->flow, LIE_OUTPUT_SLOTS);
  pthread_mutex_lock(&w->gate);
  --w->preparing;
  size_t index = 0;
  if (w->info.state != LIE_READY || atomic_load(&w->stop))
    result = 1;
  else {
    while (index < LIE_CORE_JOBS && w->jobs[index])
      ++index;
    if (index == LIE_CORE_JOBS)
      result = 2;
  }
  if (!result) {
    j->prefill = w->prefill;
    w->jobs[index] = j;
    ++w->info.queued;
    *out = j;
    trace_job_locked(w,j,LIE_TRACE_ADMITTED,LIE_OK,0,0,0,true);
  }
  pthread_mutex_unlock(&w->gate);
  if (result) {
    (void)lie_flow_cancel(j->flow);
    atomic_store(&j->refs, 1);
    job_drop(j);
    return result;
  }
  signal_fd(w->wake);
  signal_fd(w->notice);
  return 0;
prepare_failed:
  if (j) {
    lie_loop_detector_destroy(j->loop_detector);
    if (j->flow) {
      (void)lie_flow_cancel(j->flow);
      (void)lie_flow_destroy(&j->flow);
    }
    free(j->request_storage);
    free(j->output_ids);
    free(j->scores);
    free(j->score_offsets);
    free(j->schedule);
    free(j);
  }
  pthread_mutex_lock(&w->gate);
  --w->preparing;
  pthread_mutex_unlock(&w->gate);
  return 3;
}
int lie_core_submit(lie_core *w,const lie_core_request *r,lie_job **out){
    return lie_core_submit_steering(w,r,NULL,out);
}
lie_flow *lie_job_flow(lie_job *j) {
    if(!j||j->output_mode==2)return NULL;
    j->output_mode=1;return j->flow;
}
static bool semantic_mode(lie_job *j) {
    if(!j||j->output_mode==1)return false;
    if(!j->events){lie_job_info info;lie_job_snapshot(j,&info);
        j->events=lie_event_stream_create(j,j->flow,&j->request,info.max_decode_output_tokens,
            j->output_identity,&j->reasoning_format);}
    if(!j->events)return false;
    j->output_mode=2;atomic_store(&j->semantic_active,true);return true;
}
int lie_job_event_fd(lie_job *j){return semantic_mode(j)?lie_flow_fd(j->flow,LIE_FLOW_OUTPUT_READY):-1;}
lie_flow_status lie_job_event_drain(lie_job *j){return semantic_mode(j)?lie_flow_drain(j->flow,LIE_FLOW_OUTPUT_READY):LIE_FLOW_INVALID;}
lie_flow_status lie_job_event_request(lie_job *j,uint64_t n){return semantic_mode(j)?lie_flow_request(j->flow,n):LIE_FLOW_INVALID;}
lie_flow_status lie_job_event_next(lie_job *j,lie_event *e){
    if(!semantic_mode(j))return LIE_FLOW_INVALID;
    lie_flow_status rc=lie_event_stream_next(j->events,e);
    if(rc==LIE_FLOW_OK&&e->kind==LIE_EVENT_TURN_END)atomic_store(&j->semantic_done,true);
    return rc;
}
lie_flow_status lie_job_event_release(lie_job *j,lie_event_ticket t){return semantic_mode(j)?lie_event_stream_release(j->events,t):LIE_FLOW_INVALID;}
bool lie_job_semantic_cancelled(lie_job *j){return atomic_load(&j->cancel);}
void lie_job_semantic_result(lie_job *j,unsigned calls,const char *error){
    pthread_mutex_lock(&j->gate);
    bool first=!j->info.semantic_checked;
    if(first){j->info.semantic_checked=true;j->info.tool_calls=calls;
        if(error){j->info.output_invalid=true;j->info.finish=LIE_FINISH_INVALID;snprintf(j->info.error,256,"%s",error);}}
    pthread_mutex_unlock(&j->gate);
    if(first&&error){pthread_mutex_lock(&j->owner->gate);++j->owner->info.output_validation_errors;pthread_mutex_unlock(&j->owner->gate);}
}
void lie_job_cancel(lie_job *j) {
    lie_flow_state state; (void)lie_flow_snapshot(j->flow,&state);
    if (state.terminal_observed && (!atomic_load(&j->semantic_active)||atomic_load(&j->semantic_done))) return;
    bool first=!atomic_exchange(&j->cancel,true);
    pthread_mutex_lock(&j->gate);
    if (j->sequence) lie_sequence_cancel(j->sequence); /* ABI latch only, no wait. */
    pthread_mutex_unlock(&j->gate);
    /* Never nest metadata gates or wait for provider completion. This records
     * first cancellation observed within the owner dispatch interval, not HIP
     * submission, kernel preemption or every possible cancellation race. */
    lie_core *w=j->owner;
    if (first) {
        pthread_mutex_lock(&w->gate);
        if (j->executing) {
            if (w->info.executor_phase==LIE_EXECUTOR_PREFILL) ++w->info.cancel_during_prefill;
            else if (w->info.executor_phase==LIE_EXECUTOR_DECODE) ++w->info.cancel_during_decode;
        }
        pthread_mutex_unlock(&w->gate);
    }
    (void)lie_flow_cancel(j->flow); signal_fd(w->wake);
}
void lie_job_release(lie_job *j) { lie_job_cancel(j); job_drop(j); }
