/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void lie_core_append_lifecycle_error(lie_error *error,
                                     const lie_error *secondary,
                                     const char *phase,
                                     const char *fallback) {
  const char *message = secondary->message[0] ? secondary->message : fallback;
  if (!error->message[0]) {
    snprintf(error->message, sizeof(error->message), "%s", message);
    return;
  }
  char earlier[sizeof(error->message)];
  snprintf(earlier, sizeof(earlier), "%s", error->message);
  snprintf(error->message, sizeof(error->message), "%.110s; %s: %.110s",
           earlier, phase, message);
}

/* Prompt preparation owns the close policy, including admission's hand-off.
 * Preserve a prior refusal while making a failed close observable. */
lie_status lie_core_close_vision_prompt(lie_vision_prompt **vision,
                                        lie_error *error) {
  if (!*vision)
    return LIE_OK;
  lie_error closed = {0};
  if (lie_vision_prompt_close(vision, &closed) == LIE_OK)
    return LIE_OK;
  lie_core_append_lifecycle_error(error, &closed, "close",
                                  "vision_prompt_close_failed");
  return LIE_BACKEND_FAILED;
}

static lie_prepare_result reject_prompt(lie_core *w, size_t index,
                                        lie_vision_prompt **vision,
                                        lie_job_finish finish,
                                        const char *message,
                                        bool poison) {
  lie_error failure = {0};
  if (message)
    snprintf(failure.message, sizeof(failure.message), "%s", message);
  if (lie_core_close_vision_prompt(vision, &failure) != LIE_OK) {
    finish = LIE_FINISH_BACKEND;
    poison = true;
  }
  if (poison)
    lie_worker_poison(w, &failure);
  lie_core_finish_job(w, index, finish, failure.message);
  return LIE_PREP_FINISHED;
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

/* The provider's complete suffix counts against the reasoning budget. Use the
 * effective output limit after tokenization, including the remaining context. */
static unsigned inherited_reasoning_cap(unsigned budget, unsigned reserve,
                                       unsigned output_limit, unsigned close_count) {
  if (output_limit <= close_count)
    return 0;
  if (!reserve)
    reserve = 1;
  if (reserve > output_limit - close_count)
    reserve = output_limit - close_count;
  unsigned cap = output_limit - reserve;
  if (budget && budget < cap)
    cap = budget;
  return cap >= close_count ? cap : 0;
}

/* Construct and validate the prompt before a provider sequence is published.
 * The prepared vision prompt transfers to admission only on success. */
lie_prepare_result lie_core_prepare_prompt(lie_core *w, size_t index,
                                           const lie_core_owner_view *wi,
                                           lie_core_prompt_preparation *out) {
  lie_job *j = w->jobs[index];
  lie_error error = {0};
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
          !(wi->vision_format_mask & (1u << r->images[k].format))) {
        lie_core_finish_job(w, index, LIE_FINISH_INVALID,
                   "unsupported image encoding");
        return LIE_PREP_FINISHED;
      }
      pixels += (uint64_t)d.width * d.height;
      bytes += r->images[k].bytes;
    }
    if (pixels > wi->vision_max_pixels ||
        bytes > wi->vision_max_encoded_bytes) {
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
      if (vision) {
        /* A failed close must not hide the overflow that required this retry.
         * Keep a provider diagnostic, or the shared context-budget refusal
         * when preparation succeeded but its physical prompt did not fit. */
        lie_error close_error = error;
        if (!close_error.message[0])
          snprintf(close_error.message, sizeof(close_error.message),
                   "context_budget_exceeded");
        if (lie_core_close_vision_prompt(&vision, &close_error) != LIE_OK) {
          lie_worker_poison(w, &close_error);
          lie_core_finish_job(w, index, LIE_FINISH_BACKEND,
                              close_error.message);
          return LIE_PREP_FINISHED;
        }
      }
      if (!truncate_turn(r))
        break;
      error = (lie_error){0};
    } while (true);
  }
  /* Retain the returned requirement even when it exceeds prompt storage.
   * Never publish it as prepared token IDs or use it to alter admission. */
  j->prompt_budget = (lie_prompt_budget_info){
      .abi_version = LIE_PROMPT_BUDGET_ABI,
      .struct_bytes = sizeof(j->prompt_budget),
      .job_id = j->trace_id,
      .context_tokens = w->options.context,
      .prompt_tokens_required = j->tokens,
      .requested_output_tokens = j->automatic_output ? 0 : r->max_tokens,
      .output_limit = j->output_limit,
      .tokenizer_status = rc,
      .observed = true,
      .prompt_tokens_valid = rc == LIE_OK || rc == LIE_BUFFER_SMALL,
      .automatic_output = j->automatic_output};
  if (rc != LIE_OK || !j->tokens || j->tokens >= w->options.context ||
      (!j->automatic_output &&
       j->request.max_tokens > w->options.context - j->tokens)) {
    return reject_prompt(w, index, &vision,
                         rc == LIE_BACKEND_FAILED ? LIE_FINISH_BACKEND
                                                  : LIE_FINISH_INVALID,
                         rc == LIE_OK || rc == LIE_BUFFER_SMALL
                             ? "context_budget_exceeded" : error.message,
                         rc == LIE_BACKEND_FAILED);
  }
  if (j->automatic_output && j->output_limit > w->options.context - j->tokens)
    j->output_limit = (unsigned)(w->options.context - j->tokens);
  j->prompt_budget.output_limit = j->output_limit;
  j->prompt_budget.fits_context_budget = true;
  if (j->reasoning.active && (r->chat.reasoning.budget_tokens || j->reasoning_answer_reserve || j->reasoning_draft ||
                              j->recover_reasoning_eos ||
                              j->loop_options.mode == LIE_LOOP_CLOSE_REASONING)) {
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
      budget = inherited_reasoning_cap(budget, j->reasoning_answer_reserve,
                                       j->output_limit, (unsigned)j->reasoning_close_count);
      j->request.chat.reasoning.budget_tokens = budget;
    }
    if (rc != LIE_OK || (budget && !j->reasoning_close_count) ||
        j->reasoning_close_count > LIE_REASONING_CLOSE_MAX ||
        (budget && (budget < j->reasoning_close_count ||
                    budget >= j->output_limit))) {
      return reject_prompt(w, index, &vision,
                           rc == LIE_BACKEND_FAILED ? LIE_FINISH_BACKEND
                                                    : LIE_FINISH_INVALID,
                           rc == LIE_OK
                               ? "reasoning_budget_requires_close_and_answer_room"
                               : error.message,
                           rc == LIE_BACKEND_FAILED);
    }
    pthread_mutex_lock(&j->gate);
    j->info.reasoning_token_limit = budget;
    pthread_mutex_unlock(&j->gate);
  }
  if (j->schedule &&
      j->schedule->steps[j->schedule->count - 1].position >=
          j->tokens + j->output_limit) {
    return reject_prompt(w, index, &vision, LIE_FINISH_INVALID,
                         "steering_schedule_outside_generation", false);
  }
  for (size_t k = 0; k < j->tokens; ++k)
    if (j->prompt[k] < 0 || (uint32_t)j->prompt[k] >= wi->vocab_tokens) {
      return reject_prompt(w, index, &vision, LIE_FINISH_INVALID,
                           "invalid_prompt_token", false);
    }
  out->vision = vision;
  out->tools = tools;
  out->tool_count = tool_count;
  return LIE_PREP_READY;
}
