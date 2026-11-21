/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "lie/core.h"
#include "lie/inference.h"
#include <pthread.h>
#include <stdio.h>
#include <string.h>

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
  if (j->reasoning_draft) n += lie_reasoning_draft_bytes();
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
lie_status lie_core_preparation_snapshot(lie_core *w, lie_preparation_info *out,
    lie_error *e) {
    if(!w||!out||out->abi_version!=LIE_PREPARATION_INFO_ABI||out->struct_bytes!=sizeof(*out)){
        if(e)snprintf(e->message,sizeof(e->message),"invalid preparation snapshot");
        return LIE_INVALID;
    }
    pthread_mutex_lock(&w->gate);*out=w->preparation_info;pthread_mutex_unlock(&w->gate);
    return LIE_OK;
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
lie_status lie_core_kernel_plan_snapshot(lie_core *w,
    lie_kernel_plan_info *out,lie_error *e) {
    if(!w||!out||out->abi_version!=LIE_KERNEL_PLAN_ABI||
       out->struct_bytes!=sizeof(*out)){
        if(e)snprintf(e->message,sizeof(e->message),"invalid kernel plan snapshot");
        return LIE_INVALID;
    }
    pthread_mutex_lock(&w->gate);*out=w->kernel_plan;pthread_mutex_unlock(&w->gate);
    return LIE_OK;
}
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
