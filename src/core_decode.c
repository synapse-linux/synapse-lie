/* SPDX-License-Identifier: MIT */
#include "core_decode_internal.h"
#include <stdio.h>

/* Resolve the output budget before batch admission. The owner alone changes
 * forcing_reasoning; the inference layer receives only the bounded row. */
static uint32_t decode_step_budget(lie_job *j,
                                   const lie_core_owner_view *wi,
                                   uint64_t boundary) {
  uint32_t steps =
      wi->speculative_supported && !j->request.stop_count &&
              !j->request.generation.logprobs &&
              !j->request.generation.logit_bias_count
          ? (j->output_limit - j->info.output_tokens < wi->mtp_max_output_tokens
                 ? j->output_limit - j->info.output_tokens
                 : wi->mtp_max_output_tokens)
          : 1;
  if (boundary - j->position < steps)
    steps = (uint32_t)(boundary - j->position);
  if (j->close_repeated_reasoning_object && j->reasoning.active && j->reasoning_close_count &&
      !j->reasoning_close_offset && !j->forcing_reasoning &&
      j->output_limit - j->info.output_tokens > j->reasoning_close_count) {
    if (!j->reasoning.pending_bytes && lie_reasoning_draft_matched(j->reasoning_draft))
      j->forcing_reasoning = true;
    else if (lie_reasoning_draft_single_step(j->reasoning_draft))
      steps = 1;
  }
  /* A burst can break a detected cycle or finish reasoning after the alert.
   * Act only on the committed suffix, with room for the close and an answer. */
  if (j->loop_options.mode == LIE_LOOP_CLOSE_REASONING &&
      j->loop_report.active && j->loop_report.reasoning && j->reasoning.active &&
      j->reasoning_close_count && !j->reasoning_close_offset &&
      j->output_limit - j->info.output_tokens > j->reasoning_close_count)
    j->forcing_reasoning = true;
  if (j->request.chat.reasoning.budget_tokens && j->reasoning_close_count &&
      j->reasoning.active && !j->forcing_reasoning) {
    unsigned close_at = j->request.chat.reasoning.budget_tokens -
                        (unsigned)j->reasoning_close_count;
    if (j->info.reasoning_tokens >= close_at) {
      j->forcing_reasoning = true;
      steps = 1;
    } else if (steps > close_at - j->info.reasoning_tokens) {
      steps = close_at - j->info.reasoning_tokens;
    }
  }
  /* Preserve the complete provider-declared close suffix after the marker. */
  if (j->forcing_reasoning)
    steps = 1;
  return steps;
}

/* Preserve slot traversal order: it is also the row order for admission,
 * output-credit reservation and completion publication. */
static size_t collect_decode_rows(lie_core *w, const lie_core_owner_view *wi,
                                  lie_inference_row *rows, size_t *indices) {
  size_t n = 0;
  lie_job *slots[LIE_CORE_JOBS];
  /* Only this worker retires jobs. A concurrent admission after this snapshot
   * remains signalled for the next owner turn, without eight gate acquisitions
   * per decode attempt. */
  pthread_mutex_lock(&w->gate);
  for (size_t i = 0; i < LIE_CORE_JOBS; ++i)
    slots[i] = w->jobs[i];
  pthread_mutex_unlock(&w->gate);
  for (size_t i = 0; i < LIE_CORE_JOBS; ++i) {
    lie_job *j = slots[i];
    uint64_t boundary = j ? lie_core_steering_boundary(j) : 0;
    if (j && j->sequence && !j->executing && j->fed == j->tokens && !j->capture_pending &&
        !j->finish_pending && boundary > j->position &&
        !atomic_load(&j->cancel) && !atomic_load(&w->stop)) {
      indices[n] = i;
      rows[n] = (lie_inference_row){
          .sequence = j->sequence,
          .flow = j->flow,
          .position = j->position,
          .context = w->options.context,
          .vocab = wi->vocab_tokens,
          .step_tokens = decode_step_budget(j, wi, boundary),
      };
      ++n;
    }
  }
  return n;
}


bool lie_core_complete_decode_batch(lie_core *w,lie_inference_row *rows,const size_t *indices,
    size_t n,bool *forced_rows,lie_inference_batch *batch,lie_status rc,lie_error *error) {
  lie_core_decode_output output={0};
  rc=lie_core_validate_decode_batch(w,rows,indices,n,forced_rows,&output,rc,error);
  if(rc!=LIE_OK) {
    if(!error->message[0])snprintf(error->message,sizeof(error->message),"executor_dispatch_failed");
    lie_worker_poison(w,error);
  }
  return lie_core_publish_decode_batch(w,rows,indices,n,forced_rows,&output,rc,error,batch->selected>0);
}
bool lie_core_decode_ready(lie_core *w) {
  if(w->execution_decode.ticket)return lie_core_stream_decode_step(w);
  if(w->cold_prefill_owner)return false;
  lie_inference_row rows[LIE_CORE_JOBS] = {0};
  bool forced_rows[LIE_CORE_JOBS] = {0};
  size_t indices[LIE_CORE_JOBS];
  lie_core_owner_view wi = lie_core_owner_snapshot(w);
  if (wi.state != LIE_READY)
    return false;
  size_t n = collect_decode_rows(w, &wi, rows, indices);
  if (!n)
    return false;
  lie_inference_batch batch = {0};
  lie_error error = {0};
  lie_status rc = lie_inference_prepare(rows, n, wi.native_batch_capacity,
                                        &batch, &error);
  for (size_t i = 0; i < n; ++i) {
    lie_job *j = w->jobs[indices[i]];
    if (j->output_blocked != rows[i].blocked)
      lie_core_set_output_blocked(w, j, rows[i].blocked);
  }
  if(rc==LIE_OK && batch.selected && w->execution)
    return lie_core_stream_decode_begin(w,rows,indices,n,&batch,&wi,&error);
  if (rc == LIE_OK && batch.selected)
    rc = lie_core_dispatch_decode_batch(w, rows, indices, n, &batch, &wi,
                               forced_rows, &error);
  return lie_core_complete_decode_batch(w,rows,indices,n,forced_rows,&batch,rc,&error);
}
