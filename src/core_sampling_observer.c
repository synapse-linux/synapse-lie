/* SPDX-License-Identifier: MIT */
#include "core_sampling_observer.h"
#include <stdio.h>
#include <string.h>

static lie_status refuse(lie_error *e, lie_status status, const char *text) {
  if (e) snprintf(e->message, sizeof(e->message), "%s", text);
  return status;
}
static void add(uint64_t *counter) { if (*counter != UINT64_MAX) ++*counter; }
static lie_status configure(lie_core *w, const lie_core_sampling_observer *observer,
                            bool first_dispatch_only, lie_error *e) {
  if (!w || (observer && (observer->abi_version != LIE_CORE_SAMPLING_OBSERVER_ABI ||
      observer->struct_bytes != sizeof(*observer) || !observer->observe ||
      !observer->max_events || observer->max_events > LIE_CORE_SAMPLING_MAX_EVENTS)))
    return refuse(e, LIE_INVALID, "invalid core sampling observer");
  if (observer && w->options.expert_stream.enabled)
    return refuse(e, LIE_UNSUPPORTED, "sampling observer requires synchronous decode dispatch");
  pthread_mutex_lock(&w->gate);
  lie_status rc = atomic_load(&w->stop) ? LIE_CANCELLED :
      w->info.state == LIE_FAILED ? LIE_BACKEND_FAILED : LIE_OK;
  if (rc == LIE_OK && (w->preparing || w->dispatch)) rc = LIE_RESOURCE_LIMIT;
  for (size_t i = 0; rc == LIE_OK && i < LIE_CORE_JOBS; ++i)
    if (w->jobs[i]) rc = LIE_RESOURCE_LIMIT;
  if (rc == LIE_OK && observer && w->sampling_observation.revision == UINT64_MAX)
    rc = LIE_RESOURCE_LIMIT;
  if (rc == LIE_OK) {
    w->sampling_first_dispatch_only = observer && first_dispatch_only;
    if (observer) {
      uint64_t next = w->sampling_observation.revision + 1;
      w->sampling_observer = *observer;
      w->sampling_observation = (lie_core_sampling_info){
          .abi_version=LIE_CORE_SAMPLING_OBSERVER_ABI,
          .struct_bytes=sizeof(w->sampling_observation), .revision=next, .enabled=1};
    } else {
      w->sampling_observer = (lie_core_sampling_observer){0};
      w->sampling_observation.enabled = 0;
    }
  }
  pthread_mutex_unlock(&w->gate);
  return rc == LIE_OK ? rc : refuse(e, rc, "sampling observer requires no admitted jobs");
}
lie_status lie_core_sampling_observer_configure(lie_core *w,
    const lie_core_sampling_observer *observer, lie_error *e) {
  return configure(w, observer, false, e);
}
lie_status lie_core_sampling_observer_configure_initial(lie_core *w,
    const lie_core_sampling_observer *observer, lie_error *e) {
  return configure(w, observer, true, e);
}
lie_status lie_core_sampling_observer_snapshot(lie_core *w,
    lie_core_sampling_info *out, lie_error *e) {
  if (!w || !out || out->abi_version != LIE_CORE_SAMPLING_OBSERVER_ABI ||
      out->struct_bytes != sizeof(*out))
    return refuse(e, LIE_INVALID, "invalid sampling observer snapshot");
  pthread_mutex_lock(&w->gate);
  *out = w->sampling_observation;
  out->abi_version = LIE_CORE_SAMPLING_OBSERVER_ABI;
  out->struct_bytes = sizeof(*out);
  pthread_mutex_unlock(&w->gate);
  return LIE_OK;
}
typedef struct {
  lie_core *core;
  lie_inference_row *rows;
  const size_t *indices;
  size_t map[LIE_DECODE_MAX_ROWS], count;
  const bool *forced;
  lie_inference_batch *batch;
  lie_error *operation_error;
  bool called, completed, repeated, capture_failed;
  lie_status operation_status;
} observation_run;

static void emit(observation_run *run, size_t selected,
                 lie_core_sampling_kind kind, lie_status status,
                 const lie_sampling_observation *decision,
                 const lie_sampling_scope_controls *controls) {
  lie_core *w = run->core;
  lie_core_sampling_event event = {.abi_version=LIE_CORE_SAMPLING_OBSERVER_ABI,
      .struct_bytes=sizeof(event), .kind=kind, .status=status,
      .decision=decision, .controls=controls};
  if (selected < run->count) {
    size_t i = run->map[selected]; lie_job *j = w->jobs[run->indices[i]];
    event.job_id = j->trace_id; event.output_identity = j->output_identity;
    event.position_before = run->rows[i].position;
    event.reserved_tokens = (uint32_t)run->rows[i].reservation.tokens;
    event.reasoning_before = j->reasoning.active;
    event.forced = run->forced[i];
    if (kind == LIE_CORE_SAMPLING_END) event.outcome = &run->rows[i].burst;
  }
  pthread_mutex_lock(&w->gate);
  bool deliver = w->sampling_observation.delivered_events < w->sampling_observer.max_events;
  if (deliver) add(&w->sampling_observation.delivered_events);
  else {
    run->capture_failed = true;
    add(&w->sampling_observation.missed_events);
    w->sampling_observation.capture_failed = 1;
  }
  pthread_mutex_unlock(&w->gate);
  if (deliver) w->sampling_observer.observe(w->sampling_observer.context, &event);
}
static void observe(void *context, size_t row, const lie_sampling_observation *decision,
                      const lie_sampling_scope_controls *controls) {
  emit(context, row, LIE_CORE_SAMPLING_DECISION, LIE_OK, decision, controls);
}
static void missed(void *context, size_t row, lie_status reason) {
  observation_run *run = context;
  run->capture_failed = true;
  pthread_mutex_lock(&run->core->gate);
  add(&run->core->sampling_observation.missed_events);
  run->core->sampling_observation.capture_failed = 1;
  pthread_mutex_unlock(&run->core->gate);
  emit(run, row, LIE_CORE_SAMPLING_MISSED, reason, NULL, NULL);
}
static lie_status operation(void *context, lie_error *e) {
  observation_run *run = context;
  if (run->called) { run->repeated = true; return LIE_INVALID; }
  run->called = true;
  (void)e;
  run->operation_status = lie_inference_run(run->batch, run->operation_error);
  run->completed = true;
  return run->operation_status;
}
lie_status lie_core_run_sampling_observed(lie_core *w, lie_inference_row *rows,
    const size_t *indices, size_t n, lie_inference_batch *batch,
    const bool *forced, lie_error *error) {
  observation_run run = {.core=w, .rows=rows, .indices=indices, .forced=forced,
      .batch=batch, .operation_error=error, .operation_status=LIE_BACKEND_FAILED};
  lie_sequence *sequences[LIE_DECODE_MAX_ROWS];
  bool observe_batch = !w->sampling_first_dispatch_only;
  for (size_t i = 0; i < n; ++i) if (rows[i].selected) {
    if (!observe_batch && w->jobs[indices[i]]->info.output_tokens == 0)
      observe_batch = true;
    run.map[run.count] = i; sequences[run.count++] = rows[i].sequence;
  }
  if (!observe_batch) return lie_inference_run(batch, error);
  for (size_t i = 0; i < run.count; ++i)
    emit(&run, i, LIE_CORE_SAMPLING_BEGIN, LIE_OK, NULL, NULL);
  lie_sampling_scope_observer observer = {LIE_SAMPLING_SCOPE_ABI,
      sizeof(observer), observe, missed, &run};
  lie_sampling_scope_info info = {.abi_version=LIE_SAMPLING_SCOPE_ABI,
                                  .struct_bytes=sizeof(info)};
  lie_error diagnostic_error = {{0}};
  lie_status scope_status = lie_sequences_sampling_observed(sequences, run.count,
      &observer, operation, &run, &info, &diagnostic_error);
  /* Admission refusal is not a numerical attempt. Execute the original call
   * once; record that this diagnostic scope cannot qualify a capture. */
  bool incomplete = !run.called || scope_status != run.operation_status ||
      info.capture_failed || run.repeated || !info.observed_events;
  if (!run.called) (void)operation(&run, error);
  if (!run.completed && error && !error->message[0]) *error = diagnostic_error;
  for (size_t i = 0; i < run.count; ++i)
    emit(&run, i, LIE_CORE_SAMPLING_END, run.operation_status, NULL, NULL);
  pthread_mutex_lock(&w->gate);
  add(&w->sampling_observation.scopes);
  if (incomplete || run.capture_failed || !run.completed) {
    add(&w->sampling_observation.incomplete_scopes);
    w->sampling_observation.capture_failed = 1;
  }
  w->sampling_observation.last_scope_status = scope_status;
  w->sampling_observation.last_operation_status = run.operation_status;
  pthread_mutex_unlock(&w->gate);
  return run.operation_status;
}
