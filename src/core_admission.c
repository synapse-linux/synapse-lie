/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "output_json.h"
#include "lie/tool_format.h"
#include <openssl/evp.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

lie_status lie_core_steering_apply(lie_job *j,lie_error *e){
    if(!j->owner->steering_path)return LIE_OK;
    pthread_mutex_lock(&j->gate);bool pending=j->steering.pending;
    lie_steering_settings settings=j->steering.requested;uint64_t ticket=j->steering.submitted;
    pthread_mutex_unlock(&j->gate);if(!pending)return LIE_OK;
    lie_status rc=lie_sequence_change_steering(j->sequence,&settings,e);
    if(rc==LIE_OK&&lie_worker_steering_refresh(j,e)!=LIE_OK)rc=LIE_BACKEND_FAILED;
    if(rc==LIE_OK&&(j->steering.policy.settings.ffn!=settings.ffn||j->steering.policy.settings.attention!=settings.attention)){
      rc=LIE_BACKEND_FAILED;if(e)snprintf(e->message,sizeof(e->message),"steering change did not confirm requested scales");
    }
    pthread_mutex_lock(&j->gate);
    j->steering.pending=false;j->steering.completed=ticket;j->steering.status=rc;
    if(rc==LIE_OK)j->steering.applied_position=j->position;
    snprintf(j->steering.error,sizeof(j->steering.error),"%s",rc!=LIE_OK&&e?e->message:"");
    pthread_mutex_unlock(&j->gate);
    lie_worker_signal_fd(j->owner->notice);lie_worker_signal_fd(lie_flow_fd(j->flow,LIE_FLOW_OUTPUT_READY));
    /* Pure refusal leaves this job usable. A mutating provider failure is
     * fatal to the shared model and is propagated to the owner below. */
    return rc==LIE_BACKEND_FAILED?rc:LIE_OK;
}
/* Existing owner only. A plan is fixed before publication; no client polling
 * decides where a change occurs, and no speculative burst may cross it. */
lie_status lie_core_steering_schedule_apply(lie_job *j,lie_error *e){
    uint64_t boundary=lie_worker_steering_boundary(j);
    if(boundary>j->position)return LIE_OK;
    if(boundary<j->position){
      if(e)snprintf(e->message,sizeof(e->message),"steering schedule boundary %llu crossed at %u",(unsigned long long)boundary,j->position);
      return LIE_BACKEND_FAILED;
    }
    size_t index=j->schedule->completed;
    lie_status rc=lie_sequence_change_steering(j->sequence,&j->schedule->steps[index].settings,e);
    if(rc==LIE_OK&&lie_worker_steering_refresh(j,e)!=LIE_OK)rc=LIE_BACKEND_FAILED;
    if(rc==LIE_OK&&(j->steering.policy.settings.ffn!=j->schedule->steps[index].settings.ffn||
       j->steering.policy.settings.attention!=j->schedule->steps[index].settings.attention)){
      rc=LIE_BACKEND_FAILED;if(e)snprintf(e->message,sizeof(e->message),"steering schedule did not confirm requested scales");
    }
    pthread_mutex_lock(&j->gate);
    j->schedule->results[index]=(lie_steering_step_result){true,rc==LIE_OK,rc,j->position};
    ++j->schedule->completed;if(rc==LIE_OK)++j->schedule->applied;
    pthread_mutex_unlock(&j->gate);
    lie_worker_signal_fd(j->owner->notice);
    return rc;
}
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
bool lie_core_steering_settings_valid(const lie_steering_settings *s){
    return s&&s->abi_version==LIE_STEERING_POLICY_ABI&&s->struct_bytes==sizeof(*s)&&
           isfinite(s->ffn)&&fabsf(s->ffn)<=100&&isfinite(s->attention)&&fabsf(s->attention)<=100;
}
/* FINISHED retires the slot; callers must not access the borrowed job again. */
/* Verify the provider's forced suffix against the immutable model format
 * before sequence creation or prefill. This keeps channel parsing and forced
 * output tied to the same model-owned descriptor. */
static lie_status validate_reasoning_close(lie_core *w, lie_job *j,
                                           lie_error *e) {
  const char *expected = j->reasoning_format.close_text;
  size_t expected_bytes = strlen(expected), matched = 0;
  if (!expected_bytes || !j->reasoning_close_count ||
      j->reasoning_close_count > LIE_REASONING_CLOSE_MAX)
    goto mismatch;
  for (size_t i = 0; i < j->reasoning_close_count; ++i) {
    int32_t token = j->reasoning_close[i];
    if (token < 0 || (uint32_t)token >= w->info.model.vocab_tokens)
      goto mismatch;
    uint32_t stop = 0;
    lie_status rc = lie_model_token_is_stop(w->model, token, &stop, e);
    if (rc != LIE_OK)
      return rc;
    if (stop)
      goto mismatch;
    char text[LIE_REASONING_CLOSE_BYTES + 1];
    size_t bytes = 0;
    rc = lie_model_token_text(w->model, token, text, sizeof(text), &bytes, e);
    if (rc != LIE_OK)
      return rc;
    if (!bytes || bytes > expected_bytes - matched ||
        memcmp(expected + matched, text, bytes))
      goto mismatch;
    matched += bytes;
  }
  if (matched == expected_bytes)
    return LIE_OK;
mismatch:
  if (e)
    snprintf(e->message, sizeof(e->message),
             "model_reasoning_close_format_mismatch");
  return LIE_UNSUPPORTED;
}

lie_prepare_result lie_core_prepare_job(lie_core *w, size_t index,
                                      const lie_core_info *wi) {
  lie_job *j = w->jobs[index];
  lie_error error = {0};
  if (wi->active >= w->options.max_active)
    return LIE_PREP_WAIT;
  j->prompt = malloc((size_t)w->options.context * sizeof(*j->prompt));
  if (!j->prompt) {
    lie_core_finish_job(w, index, LIE_FINISH_BACKEND, "allocation_failed");
    return LIE_PREP_FINISHED;
  }
  lie_core_request *r = &j->request;
  if (r->image_count) {
    uint64_t pixels = 0, bytes = 0;
    for (size_t k = 0; k < r->image_count; ++k) {
      lie_image_dimensions d;
      if (lie_image_inspect(&r->images[k], &d, &error) != LIE_OK ||
          !(wi->vision.format_mask & (1u << r->images[k].format))) {
        lie_core_finish_job(w, index, LIE_FINISH_INVALID,
                   "unsupported image encoding");
        return LIE_PREP_FINISHED;
      }
      pixels += (uint64_t)d.width * d.height;
      bytes += r->images[k].bytes;
    }
    if (pixels > wi->vision.max_pixels ||
        bytes > wi->vision.max_encoded_bytes) {
      lie_core_finish_job(w, index, LIE_FINISH_INVALID, "model image budget exceeded");
      return LIE_PREP_FINISHED;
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
      lie_core_finish_job(w, index, LIE_FINISH_INVALID, "invalid_tool_choice");
      return LIE_PREP_FINISHED;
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
      lie_worker_poison(w, &error);
    lie_core_finish_job(
        w, index,
        rc == LIE_BACKEND_FAILED ? LIE_FINISH_BACKEND : LIE_FINISH_INVALID,
        rc == LIE_OK || rc == LIE_BUFFER_SMALL ? "context_budget_exceeded"
                                               : error.message);
    return LIE_PREP_FINISHED;
  }
  if (j->automatic_output && j->output_limit > w->options.context - j->tokens)
    j->output_limit = (unsigned)(w->options.context - j->tokens);
  if (r->chat.reasoning.budget_tokens &&
      r->chat.reasoning.mode == LIE_THINKING_ON) {
    unsigned budget = r->chat.reasoning.budget_tokens;
    rc = lie_model_reasoning_close_tokens(w->model, j->reasoning_close,
        LIE_REASONING_CLOSE_MAX, &j->reasoning_close_count, &error);
    if (rc == LIE_OK)
      rc = validate_reasoning_close(w, j, &error);
    /* An inherited server budget is only an upper bound: a smaller request
     * must not become invalid merely because the complete close suffix and
     * answer cannot fit. Explicit request budgets retain strict validation. */
    if (rc == LIE_OK && j->reasoning_close_count &&
        j->reasoning_close_count <= LIE_REASONING_CLOSE_MAX &&
        j->reasoning_budget_inherited) {
      if (budget >= j->output_limit)
        budget = j->output_limit - 1;
      if (budget < j->reasoning_close_count) {
        budget = 0;
        j->reasoning_close_count = 0;
      }
      j->request.chat.reasoning.budget_tokens = budget;
    }
    if (rc != LIE_OK || (budget && !j->reasoning_close_count) ||
        j->reasoning_close_count > LIE_REASONING_CLOSE_MAX ||
        (budget && (budget < j->reasoning_close_count ||
                    budget >= j->output_limit))) {
      if (vision) (void)lie_vision_prompt_close(&vision, NULL);
      if (rc == LIE_BACKEND_FAILED) lie_worker_poison(w, &error);
      lie_core_finish_job(w, index, rc == LIE_BACKEND_FAILED ? LIE_FINISH_BACKEND
                                                   : LIE_FINISH_INVALID,
                 rc == LIE_OK ? "reasoning_budget_requires_close_and_answer_room"
                              : error.message);
      return LIE_PREP_FINISHED;
    }
    pthread_mutex_lock(&j->gate);
    j->info.reasoning_token_limit = budget;
    pthread_mutex_unlock(&j->gate);
  }
  if(j->schedule&&j->schedule->steps[j->schedule->count-1].position>=j->tokens+j->output_limit){
    if(vision)(void)lie_vision_prompt_close(&vision,NULL);
    lie_core_finish_job(w,index,LIE_FINISH_INVALID,"steering_schedule_outside_generation");return LIE_PREP_FINISHED;
  }
  for (size_t k = 0; k < j->tokens; ++k)
    if (j->prompt[k] < 0 || (uint32_t)j->prompt[k] >= wi->model.vocab_tokens) {
      if (vision)
        (void)lie_vision_prompt_close(&vision, NULL);
      lie_core_finish_job(w, index, LIE_FINISH_INVALID, "invalid_prompt_token");
      return LIE_PREP_FINISHED;
    }
  lie_sequence *sequence = NULL;
  rc = lie_sequence_create(w->model, &sequence, &error);
  if (rc != LIE_OK) {
    if (vision)
      (void)lie_vision_prompt_close(&vision, NULL);
    if (rc == LIE_BACKEND_FAILED)
      lie_worker_poison(w, &error);
    lie_core_finish_job(w, index, LIE_FINISH_BACKEND, error.message);
    return LIE_PREP_FINISHED;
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
    lie_tool_format_plan plan;
    lie_tool_format_plan_init(&plan);
    rc = lie_tool_format_select(tools, tool_count, constraints.required, NULL,
                                LIE_TOOL_FORMAT_JSON, &plan, &error);
    if (rc == LIE_OK && plan.constrained) {
      constraints.tools = tools;
      constraints.tool_count = tool_count;
    }
    if (rc == LIE_OK &&
        (r->format != LIE_FORMAT_TEXT || plan.constrained))
      rc = lie_sequence_constrain(sequence, &constraints, &error);
  }
  if (rc == LIE_OK && r->generation.logprobs) {
    j->reporting_logits =
        calloc(wi->model.vocab_tokens, sizeof(*j->reporting_logits));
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
      lie_worker_poison(w, closed != LIE_OK ? &close_error : &error);
    lie_core_finish_job(w, index,
               rc == LIE_BACKEND_FAILED || closed != LIE_OK
                   ? LIE_FINISH_BACKEND
                   : LIE_FINISH_INVALID,
               error.message);
    return LIE_PREP_FINISHED;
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
  j->info.prefill_timing_scope=w->preparation.submit?LIE_TIMING_PREPARED_PHASES:LIE_TIMING_EXECUTOR_CALLS;
  j->info.prepared = true;
  lie_core_cache_checkpoint_targets(w, j);
  pthread_mutex_unlock(&j->gate);
  rc=lie_core_steering_schedule_apply(j,&error);
  if(rc==LIE_OK)rc=lie_worker_steering_refresh(j,&error);
  if(rc!=LIE_OK){if(rc==LIE_BACKEND_FAILED)lie_worker_poison(w,&error);lie_core_finish_job(w,index,rc==LIE_BACKEND_FAILED?LIE_FINISH_BACKEND:rc==LIE_CANCELLED?LIE_FINISH_CANCEL:LIE_FINISH_INVALID,error.message);return LIE_PREP_FINISHED;}
  if (w->store || ((w->options.prefix_cache_bytes || w->store) &&
                   w->options.cache_policy.enabled &&
                   w->options.cache_policy.text_prefix &&
                   j->request.kind != LIE_INPUT_TOKENS)) {
    j->text_complete = lie_core_cache_render_prompt(w, j);
    j->text_lookup = !j->schedule && !j->request.image_count &&
                     j->request.kind != LIE_INPUT_TOKENS &&
                     w->options.cache_policy.enabled &&
                     w->options.cache_policy.text_prefix &&
                     (j->text_complete || j->request.cache.text_bytes);
  }
  lie_worker_signal_fd(w->notice);
  return LIE_PREP_READY;
}
