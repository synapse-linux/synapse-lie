/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "lie/inference.h"
#include <math.h>
#include <stdio.h>

void lie_generation_policy_init(lie_generation_policy *p) {
  if (p)
    *p = (lie_generation_policy){
        LIE_GENERATION_POLICY_ABI,
        sizeof(*p),
        LIE_CORE_DEFAULT_OUTPUT,
        {lie_backend_is_synthetic() ? LIE_THINKING_OFF : LIE_THINKING_ON,
         LIE_REASONING_XHIGH, 0, 0, 0}, {0}, 0, 0, 0, 1, 0, false, false, 0, false, false, false};
}
lie_reasoning_options lie_core_resolve_reasoning(const lie_core_request *request,
                                                 const lie_generation_policy *policy,
                                                 bool *budget_inherited) {
  lie_reasoning_options result = request->chat.reasoning;
  if (result.mode == LIE_THINKING_DEFAULT)
    result.mode = policy->reasoning.mode;
  if (result.effort == LIE_REASONING_DEFAULT)
    result.effort = policy->reasoning.effort;
  if (!request->reasoning_history_set && !result.discard_history)
    result.discard_history = policy->reasoning.discard_history;
  bool inherit = result.mode == LIE_THINKING_ON &&
                 !result.budget_set && !result.budget_tokens;
  if (inherit)
    result.budget_tokens = policy->reasoning.budget_tokens;
  if (budget_inherited)
    *budget_inherited = inherit && (result.budget_tokens || policy->reasoning_answer_reserve);
  result.budget_set = 1;
  return result;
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
void lie_prompt_budget_info_init(lie_prompt_budget_info *out) {
  if (out)
    *out = (lie_prompt_budget_info){.abi_version = LIE_PROMPT_BUDGET_ABI,
                                  .struct_bytes = sizeof(*out)};
}
lie_status lie_core_prompt_budget_snapshot(lie_core *w,
                                           lie_prompt_budget_info *out,
                                           lie_error *error) {
  if (!w || !out || out->abi_version != LIE_PROMPT_BUDGET_ABI ||
      out->struct_bytes != sizeof(*out)) {
    if (error)
      snprintf(error->message, sizeof(error->message), "invalid prompt budget snapshot");
    return LIE_INVALID;
  }
  pthread_mutex_lock(&w->gate);
  *out = w->prompt_budget;
  out->abi_version = LIE_PROMPT_BUDGET_ABI;
  out->struct_bytes = sizeof(*out);
  pthread_mutex_unlock(&w->gate);
  return LIE_OK;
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
  if(!w||!out||out->abi_version!=LIE_TOKEN_LOOP_INFO_ABI||out->struct_bytes!=sizeof(*out)){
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
      !isfinite(p->temperature) || p->temperature < 0 || p->temperature > 2 ||
      !isfinite(p->top_p) || p->top_p < 0 || p->top_p > 1 || p->top_k < 0 ||
      p->max_output_tokens > LIE_CORE_MAX_OUTPUT ||
      (p->reasoning.mode != LIE_THINKING_ON &&
       p->reasoning.mode != LIE_THINKING_OFF) ||
      p->reasoning.effort > LIE_REASONING_XHIGH ||
      p->reasoning.discard_history > 1 || p->reasoning.budget_set > 1 ||
      p->reasoning.budget_tokens >= p->max_output_tokens ||
      p->reasoning_answer_reserve > LIE_CORE_MAX_OUTPUT ||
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
void lie_prefill_info_init(lie_prefill_info *o){
    if(o)*o=(lie_prefill_info){.abi_version=LIE_PREFILL_ABI,.struct_bytes=sizeof(*o)};
}
lie_status lie_core_set_schedule_mode(lie_core *w,lie_schedule_mode mode,lie_error *e){
    if(!w||(mode!=LIE_SCHEDULE_FAIR&&mode!=LIE_SCHEDULE_SWEEP&&
           mode!=LIE_SCHEDULE_COLD_EXCLUSIVE))return LIE_INVALID;
    pthread_mutex_lock(&w->gate);
    lie_status rc=atomic_load(&w->stop)?LIE_CANCELLED:w->info.state==LIE_FAILED?LIE_BACKEND_FAILED:LIE_OK;
    if(rc==LIE_OK&&mode!=w->scheduler.info.mode){
        bool changes_exclusivity = mode == LIE_SCHEDULE_COLD_EXCLUSIVE ||
                                   w->scheduler.info.mode == LIE_SCHEDULE_COLD_EXCLUSIVE;
        if(w->scheduler.info.revision==UINT64_MAX ||
           (changes_exclusivity && (w->info.active || w->info.queued || w->preparing)))
            rc=LIE_RESOURCE_LIMIT;
        else {w->scheduler.info.mode=mode;++w->scheduler.info.revision;}
    }
    pthread_mutex_unlock(&w->gate);
    if(rc==LIE_OK)lie_worker_signal_fd(w->wake);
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
    if(rc==LIE_OK)lie_worker_signal_fd(w->wake);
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
    if(changed)lie_worker_signal_fd(w->notice);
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
