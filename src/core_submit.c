/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "core_clock.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Credits count confirmed tokens, while flow capacity counts records. Leave
 * the public eight-token default unchanged. The internal experiment permits
 * one complete burst to be queued while another is reserved; no extra record,
 * payload allocation, consumer acknowledgement, or terminal rule is added. */
static uint64_t initial_output_credit(const lie_job *job) {
  uint64_t tokens = LIE_OUTPUT_SLOTS;
#if LIE_MTP_CREDIT_WINDOW_CANDIDATE
  const char *bursts = getenv("LIE_CORE_MTP_CREDIT_BURSTS");
  if (bursts && strcmp(bursts, "2") == 0 &&
      job->info.max_decode_output_tokens > 1) {
    uint64_t two_bursts = (uint64_t)job->info.max_decode_output_tokens * 2;
    if (two_bursts > tokens) tokens = two_bursts;
  }
#else
  (void)job;
#endif
  return tokens;
}

/* Client-side admission publishes a prepared job to the sole worker owner. */
static int submit(lie_core *w, const lie_core_request *request,
                  const lie_steering_schedule *schedule,
                  const lie_core_checkpoint_options *checkpoint, lie_job **out) {
  if (!w || !request || !out || *out ||
      request->abi_version != LIE_CORE_REQUEST_ABI ||
      request->struct_bytes != sizeof(*request))
    return 3;
  if (checkpoint && (schedule || w->steering_path ||
      request->kind != LIE_INPUT_TOKENS || request->image_count ||
      request->cache.text_bytes || request->cache.trailer_bytes || request->cache.flags))
    return 3;
  if(schedule){
    if(!w->steering_path||schedule->abi_version!=LIE_STEERING_SCHEDULE_ABI||
       schedule->struct_bytes!=sizeof(*schedule)||!schedule->count||schedule->count>LIE_STEERING_SCHEDULE_MAX||!schedule->steps)return 3;
    for(size_t i=0;i<schedule->count;++i)
      if(!lie_core_steering_settings_valid(&schedule->steps[i].settings)||schedule->steps[i].position>=w->options.context||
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
  if (!j)
    goto prepare_failed;
  if (pthread_mutex_init(&j->gate, NULL)) {
    free(j);
    j = NULL;
    goto prepare_failed;
  }
  atomic_init(&j->refs, 1); /* Sole unpublished owner until slot publication. */
  lie_flow_options options = {
      LIE_OUTPUT_SLOTS,
      LIE_CORE_TOKEN_BYTES * (w->mtp_path ? w->info.mtp.max_output_tokens : 1) +
          (request->stop_count ? LIE_STOP_BYTES : 0),
      131072};
  if (!lie_core_input_copy_sized(request, &j->request, &j->request_storage,
                                 &j->request_bytes))
    goto prepare_failed;
  if (checkpoint && !lie_core_checkpoint_admit(w, j, checkpoint))
    goto prepare_failed;
  if (request->sampling_inherit & LIE_SAMPLING_INHERIT_TEMPERATURE)
    j->request.generation.temperature = policy.temperature;
  if (request->sampling_inherit & LIE_SAMPLING_INHERIT_TOP_K)
    j->request.generation.top_k = policy.top_k;
  if (request->sampling_inherit & LIE_SAMPLING_INHERIT_TOP_P)
    j->request.generation.top_p = policy.top_p;
  j->request.sampling_inherit = 0; /* This admitted request is fully resolved. */
  if (!lie_penalty_options_resolve(&policy.penalties, &request->generation.penalties,
                                   &j->request.generation.penalties)) goto prepare_failed;
  if (!(request->generation.penalties.set & LIE_PENALTY_FREQUENCY) &&
      request->generation.frequency_penalty == 0)
    j->request.generation.frequency_penalty = policy.frequency_penalty;
  if (!(request->generation.penalties.set & LIE_PENALTY_PRESENCE) &&
      request->generation.presence_penalty == 0)
    j->request.generation.presence_penalty = policy.presence_penalty;
  j->loop_options=loop_options;lie_loop_report_init(&j->loop_report);
  lie_job_completion_info_init(&j->completion);
  if(loop_options.mode!=LIE_LOOP_OFF&&!(j->loop_detector=lie_loop_detector_create(&loop_options)))
    goto prepare_failed;
  if(schedule){
    j->schedule=calloc(1,sizeof(*j->schedule));if(!j->schedule)goto prepare_failed;
    j->schedule->abi_version=LIE_STEERING_SCHEDULE_ABI;j->schedule->struct_bytes=sizeof(*j->schedule);
    j->schedule->count=schedule->count;
    for (size_t i = 0; i < schedule->count; ++i) {
      j->schedule->steps[i] = schedule->steps[i];
      if (j->schedule->steps[i].settings.ffn == 0)
        j->schedule->steps[i].settings.ffn = 0;
      if (j->schedule->steps[i].settings.attention == 0)
        j->schedule->steps[i].settings.attention = 0;
    }
  }
  if (j->request.kind == LIE_INPUT_MESSAGES) {
    j->request.chat.reasoning = lie_core_resolve_reasoning(
        &j->request, &policy, &j->reasoning_budget_inherited);
    if (j->reasoning_budget_inherited)
      j->reasoning_answer_reserve = policy.reasoning_answer_reserve;
    bool object = policy.require_reasoning_object || policy.close_repeated_reasoning_object;
    j->require_reasoning_answer = (policy.require_reasoning_answer || object) &&
        j->request.chat.reasoning.mode == LIE_THINKING_ON &&
        j->request.format == LIE_FORMAT_TEXT && !j->request.chat.tool_count &&
        j->request.eos_policy == LIE_EOS_STOP;
    j->require_reasoning_object = j->require_reasoning_answer && object;
    j->close_repeated_reasoning_object = j->require_reasoning_object && policy.close_repeated_reasoning_object;
    /* A required answer masks EOS in reasoning. Recovery observes a naturally
     * selected terminal only on plain unconstrained thinking requests. */
    j->recover_reasoning_draft_eos = policy.recover_reasoning_draft_eos && !j->require_reasoning_answer &&
        j->request.chat.reasoning.mode == LIE_THINKING_ON && j->request.format == LIE_FORMAT_TEXT &&
        !j->request.chat.tool_count && j->request.eos_policy == LIE_EOS_STOP;
    if (j->close_repeated_reasoning_object || j->recover_reasoning_draft_eos) {
      j->reasoning_draft = lie_reasoning_draft_create();
      if (!j->reasoning_draft) goto prepare_failed;
    }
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
  atomic_store(&j->refs, 2);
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
  (void)lie_flow_request(j->flow, initial_output_credit(j));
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
    j->queue_enqueued_valid = lie_core_queue_clock_ns(&j->queue_enqueued_ns);
    w->jobs[index] = j;
    ++w->info.queued;
    *out = j;
    lie_worker_trace_job_locked(w,j,LIE_TRACE_ADMITTED,LIE_OK,0,0,0,true);
  }
  pthread_mutex_unlock(&w->gate);
  if (result) {
    (void)lie_flow_cancel(j->flow);
    atomic_store(&j->refs, 1);
    lie_core_job_drop(j);
    return result;
  }
  lie_worker_signal_fd(w->wake);
  lie_worker_signal_fd(w->notice);
  return 0;
prepare_failed:
  if (j) {
    if (j->flow)
      (void)lie_flow_cancel(j->flow);
    lie_core_job_drop(j);
  }
  pthread_mutex_lock(&w->gate);
  --w->preparing;
  pthread_mutex_unlock(&w->gate);
  return 3;
}
int lie_core_submit_steering(lie_core *w,const lie_core_request *r,
                            const lie_steering_schedule *schedule,lie_job **out){
    return submit(w,r,schedule,NULL,out);
}
int lie_core_submit_checkpoint(lie_core *w,const lie_core_request *r,
                              const lie_core_checkpoint_options *o,lie_job **out){
    return o ? submit(w,r,NULL,o,out) : 3;
}
int lie_core_submit(lie_core *w,const lie_core_request *r,lie_job **out){
    return lie_core_submit_steering(w,r,NULL,out);
}
