/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "output_json.h"
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void append_close_error(lie_error *error, const lie_error *closed,
                               const char *fallback) {
  const char *message = closed->message[0] ? closed->message : fallback;
  if (!error->message[0]) {
    snprintf(error->message, sizeof(error->message), "%s", message);
    return;
  }
  char earlier[sizeof(error->message)];
  snprintf(earlier, sizeof(earlier), "%s", error->message);
  snprintf(error->message, sizeof(error->message), "%.110s; close: %.110s",
           earlier, message);
}

/* Admission configures one provider sequence before publishing it to the
 * owner slot. The vision prompt is retired here after attachment is attempted. */
static lie_status configure_sequence(lie_core *w, lie_job *j,
                                     lie_sequence *sequence,
                                     lie_vision_prompt *vision,
                                     const lie_chat_tool *tools,
                                     size_t tool_count,
                                     const lie_core_info *wi,
                                     lie_error *error) {
  lie_core_request *r = &j->request;
  lie_status rc = vision ? lie_vision_prompt_cache_scope(vision, j->semantic_scope, error)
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
      snprintf(error->message,sizeof(error->message),"prefill cache identity unavailable");
    } else memcpy(j->semantic_scope,scope,32);
  }
  memcpy(j->cache_scope,j->semantic_scope,32);
  if (rc == LIE_OK && vision)
    rc = lie_sequence_attach_vision(sequence, vision, error);
  if (lie_core_close_vision_prompt(&vision, error) != LIE_OK)
    rc = LIE_BACKEND_FAILED;
  if (rc == LIE_OK && j->prefill.chunk_tokens != j->prefill.capacity_tokens)
    rc = lie_sequence_configure_prefill(sequence, j->prefill.chunk_tokens,
                                        j->semantic_scope, error);
  if (rc == LIE_OK && w->steering_path) {
    unsigned char combined[32];
    rc = lie_sequence_steering_cache_scope(sequence, j->semantic_scope, combined, error);
    if (rc == LIE_OK) memcpy(j->cache_scope, combined, sizeof(combined));
  }
  if (rc == LIE_OK)
    rc = lie_sequence_configure(sequence, &j->request.generation, error);
  if (rc == LIE_OK && r->eos_policy != LIE_EOS_STOP)
    rc = lie_sequence_set_eos_policy(sequence, r->eos_policy, error);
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
    bool constrained = false;
    for (size_t t = 0; t < tool_count; ++t) {
      oj_node *def = oj_parse(tools[t].definition_json,
                              strlen(tools[t].definition_json));
      const oj_node *strict = oj_field(oj_field(def, "function"), "strict");
      constrained |= strict && strict->type == OJ_BOOL && strict->boolean;
      oj_free(def);
    }
    if (constrained) {
      constraints.tools = tools;
      constraints.tool_count = tool_count;
    }
    if (r->format != LIE_FORMAT_TEXT || constrained)
      rc = lie_sequence_constrain(sequence, &constraints, error);
  }
  if (rc == LIE_OK && r->generation.logprobs) {
    j->reporting_logits =
        calloc(wi->model.vocab_tokens, sizeof(*j->reporting_logits));
    if (!j->reporting_logits) {
      rc = LIE_RESOURCE_LIMIT;
      snprintf(error->message, sizeof(error->message),
               "logprob_allocation_failed");
    }
  }
  return rc;
}

/* FINISHED retires the slot; callers must not access the borrowed job again. */
lie_prepare_result lie_core_prepare_job(lie_core *w, size_t index,
                                      const lie_core_info *wi) {
  lie_job *j = w->jobs[index];
  lie_error error = {0};
  if (wi->active >= w->options.max_active)
    return LIE_PREP_WAIT;
  lie_core_prompt_preparation prepared = {0};
  lie_prepare_result result = lie_core_prepare_prompt(w, index, wi, &prepared);
  if (result != LIE_PREP_READY)
    return result;
  lie_vision_prompt *vision = prepared.vision;
  lie_sequence *sequence = NULL;
  lie_status rc = lie_sequence_create(w->model, &sequence, &error);
  if (rc != LIE_OK) {
    lie_status closed = lie_core_close_vision_prompt(&vision, &error);
    if (rc == LIE_BACKEND_FAILED || closed != LIE_OK)
      lie_worker_poison(w, &error);
    lie_core_finish_job(w, index, LIE_FINISH_BACKEND, error.message);
    return LIE_PREP_FINISHED;
  }
  rc = configure_sequence(w, j, sequence, vision, prepared.tools,
                          prepared.tool_count, wi,
                          &error);
  if (rc != LIE_OK) {
    lie_error close_error = {0};
    lie_status closed = lie_sequence_close(&sequence, &close_error);
    if (closed != LIE_OK)
      append_close_error(&error, &close_error, "sequence_close_failed");
    if (closed != LIE_OK || rc == LIE_BACKEND_FAILED)
      lie_worker_poison(w, &error);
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
  j->info.prepared = true;
  lie_core_cache_checkpoint_targets(w, j);
  pthread_mutex_unlock(&j->gate);
  rc=lie_core_steering_schedule_apply(j,&error);
  if(rc==LIE_OK)rc=lie_core_steering_refresh(j,&error);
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
