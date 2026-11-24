/* SPDX-License-Identifier: MIT */
#include "core_decode_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

lie_status lie_core_validate_decode_batch(lie_core *w, lie_inference_row *rows,
                                        const size_t *indices, size_t n,
                                        const bool *forced_rows,
                                        lie_core_decode_output *output,
                                        lie_status rc, lie_error *error) {
  for(size_t i=0;w->steering_path&&i<n&&rc==LIE_OK;++i)if(rows[i].selected&&rows[i].outcome.status==LIE_OK){
    lie_job *j=w->jobs[indices[i]];j->position=rows[i].outcome.result.position;
    rc=lie_core_steering_refresh(j,error);
  }
  /* Validate all rows before exposing any output from a shared call. */
  for (size_t i = 0; i < n && rc == LIE_OK; ++i)
    if (rows[i].selected && rows[i].outcome.status == LIE_OK &&
        rows[i].outcome.result.emitted) {
      lie_inference_row *r = &rows[i];
      for (size_t t = 0; t < r->burst.emitted && rc == LIE_OK; ++t) {
        size_t part = 0;
        rc = lie_model_token_text(w->model, r->burst.tokens[t],
                                  (char *)r->reservation.data + output->bytes[i],
                                  r->reservation.capacity - output->bytes[i], &part,
                                  error);
        if (rc == LIE_OK && (part > r->reservation.capacity - output->bytes[i] ||
                             part > LIE_CORE_TOKEN_BYTES)) {
          snprintf(error->message, sizeof(error->message),
                   "invalid_token_text_size");
          rc = LIE_BACKEND_FAILED;
        }
        if (rc == LIE_OK) {
          lie_job *j = w->jobs[indices[i]];
          bool active = j->reasoning.active;
          size_t thought = 0, answer = 0;
          char thought_text[LIE_CORE_TOKEN_BYTES + LIE_REASONING_MARKER_BYTES];
          bool track_draft = j->reasoning_draft && active && !j->forcing_reasoning;
          if (!lie_reasoning_feed(
                  &j->reasoning, (char *)r->reservation.data + output->bytes[i], part,
                  false, track_draft ? thought_text : NULL, NULL, part + LIE_REASONING_MARKER_BYTES, &thought, &answer))
            abort();
          if (track_draft && j->reasoning.active)
            lie_reasoning_draft_token(j->reasoning_draft, thought_text, thought);
          if (active)
            ++output->reasoning_tokens[i];
          output->answer_bytes[i] += answer;
          output->bytes[i] += part;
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
        snprintf(error->message, sizeof(error->message), "executor_violated_forced_token");
        break;
      }
      if (j->request.eos_policy == LIE_EOS_IGNORE && d->stop) {
        rc = LIE_BACKEND_FAILED;
        snprintf(error->message, sizeof(error->message), "executor_violated_eos_policy");
        break;
      }
      if (j->scores && d->emitted) {
        lie_token_logprobs *score = j->scores + j->info.output_tokens;
        score->reasoning = output->reasoning_tokens[i] != 0;
        score->token.token = d->token;
        score->token.logprob =
            isfinite(j->reporting_logits[d->token])
                ? j->reporting_logits[d->token] - score->token.logprob
                : -9999.0;
        rc = lie_model_token_text(w->model, d->token, score->token.text,
                                  sizeof(score->token.text),
                                  &score->token.bytes, error);
        j->score_offsets[j->info.output_tokens] = j->scored_bytes;
        j->scored_bytes += score->token.bytes;
        for (unsigned k = 0; k < score->top_count && rc == LIE_OK; ++k)
          rc = lie_model_token_text(
              w->model, score->top[k].token, score->top[k].text,
              sizeof(score->top[k].text), &score->top[k].bytes, error);
      }
      output->original_bytes[i] = output->bytes[i];
      if (j->request.stop_count && output->bytes[i])
        memcpy(output->original[i], rows[i].reservation.data, output->bytes[i]);
      bool end = d->stop ||
                 j->info.output_tokens + d->emitted >= j->output_limit;
      size_t prefix = output->bytes[i] - output->answer_bytes[i], visible = output->answer_bytes[i];
      if (rc == LIE_OK &&
          !lie_stop_feed(&j->stop, &j->request,
                         (char *)rows[i].reservation.data + prefix, &visible,
                         rows[i].reservation.capacity - prefix,
                         end && !j->reasoning.active)) {
        rc = LIE_BACKEND_FAILED;
        snprintf(error->message, sizeof(error->message), "stop_filter_capacity");
      }
      output->bytes[i] = prefix + visible;
      output->answer_bytes[i] = visible;
      if (j->stop.matched)
        d->stop = 1;
      else if (rc == LIE_OK && d->stop && j->recover_reasoning_eos &&
               (j->info.reasoning_tokens || output->reasoning_tokens[i]) &&
               j->reasoning.active && !j->reasoning.pending_bytes && !j->forcing_reasoning &&
               !j->reasoning_close_offset && j->reasoning_close_count &&
               j->output_limit - j->info.output_tokens - d->emitted > j->reasoning_close_count &&
               (!j->reasoning_draft || lie_reasoning_draft_ended(j->reasoning_draft))) {
        int32_t terminal = -1;
        lie_status resume = lie_sequence_terminal_token(j->sequence, &terminal, error);
        if (resume == LIE_OK && terminal >= 0) {
          resume = lie_sequence_resume_after_terminal(j->sequence, d->position, error);
          if (resume == LIE_OK) {
            j->forcing_reasoning = true;
            d->stop = 0;
          }
        }
        if (resume == LIE_CANCELLED)
          rows[i].outcome.status = LIE_CANCELLED;
        else if (resume != LIE_OK && resume != LIE_UNSUPPORTED)
          rc = resume;
      }
    }
  return rc;
}
