/* SPDX-License-Identifier: MIT */
/* Synthetic readiness/retirement contract. No model weights or GPU. */
#include "lie/core.h"
#include "fake_executor.h"
#include "preparation_fixture.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static void pause_short(void) {
  struct timespec delay = {0, 1000000};
  nanosleep(&delay, NULL);
}
static lie_core_info wait_state(lie_core *core, lie_core_state state) {
  lie_core_info info = {0};
  for (unsigned attempt = 0; attempt < 3000; ++attempt) {
    lie_core_snapshot(core, &info);
    if (info.state == state) return info;
    pause_short();
  }
  assert(!"core state deadline");
  return info;
}
static lie_job_info wait_job(lie_job *job, lie_job_finish finish) {
  lie_job_info info = {0};
  for (unsigned attempt = 0; attempt < 3000; ++attempt) {
    lie_job_snapshot(job, &info);
    if (info.retired) {
      assert(info.finish == finish);
      return info;
    }
    pause_short();
  }
  assert(!"job retirement deadline");
  return info;
}
static void wait_submission(unsigned tag) {
  for (unsigned attempt = 0; attempt < 3000; ++attempt) {
    if (preparation_fixture_submitted(tag)) return;
    pause_short();
  }
  assert(!"preparation submission deadline");
}
static lie_schedule_info schedule_snapshot(lie_core *core) {
  lie_schedule_info info;
  lie_schedule_info_init(&info);
  assert(lie_core_schedule_snapshot(core, &info, NULL) == LIE_OK);
  return info;
}
static lie_core *start_chunk(unsigned chunk) {
  lie_core_options options;
  lie_core_options_init(&options);
  options.model_path = ":fixture:";
  options.context = 128;
  options.chunk = chunk;
  options.max_active = 2;
  lie_core *core = lie_core_create(&options);
  assert(core);
  wait_state(core, LIE_READY);
  return core;
}
static lie_core *start(void) { return start_chunk(4); }
static lie_job *submit(lie_core *core, int32_t tag) {
  int32_t ids[] = {0, tag, 3, 4};
  lie_core_request request;
  lie_core_request_init(&request);
  request.kind = LIE_INPUT_TOKENS;
  request.tokens = ids;
  request.token_count = 4;
  request.max_tokens = 1;
  lie_job *job = NULL;
  assert(lie_core_submit(core, &request, &job) == LIE_OK && job);
  return job;
}
static void wait_submissions(unsigned tag, unsigned count) {
  for (unsigned attempt = 0; attempt < 3000; ++attempt) {
    if (preparation_fixture_submitted(tag) >= count) return;
    pause_short();
  }
  assert(!"preparation submission count deadline");
}
static void deferred_binding_waits_at_data_dependency(void) {
  preparation_fixture_reset(2, false);
  preparation_fixture_deferred_binding();
  lie_core *core = start();
  lie_job *job = submit(core, 11);
  wait_submission(11);
  for (unsigned attempt = 0; attempt < 3000; ++attempt) {
    if (preparation_fixture_forward_waiting()) break;
    pause_short();
  }
  assert(preparation_fixture_forward_waiting());
  preparation_fixture_complete(11, false);
  lie_job_info info = wait_job(job, LIE_FINISH_LENGTH);
  assert(info.prefill_tokens == 4);
  assert(info.prefill_timing_scope == LIE_TIMING_PREPARED_PHASES);
  lie_job_release(job);
  lie_core_stop(core);
  wait_state(core, LIE_STOPPED);
  lie_core_destroy(core);
}
static void cache_restore_then_prepare_suffix(void) {
  preparation_fixture_reset(2, false);
  lie_core_options options;
  lie_core_options_init(&options);
  options.model_path = ":fixture:";
  options.context = 128;
  options.chunk = 4;
  options.max_active = 1;
  options.prefix_cache_bytes = 1024u * 1024u;
  options.cache_policy.enabled = false;
  lie_core *core = lie_core_create(&options);
  assert(core);
  wait_state(core, LIE_READY);

  lie_job *first = submit(core, 11);
  wait_submission(11);
  preparation_fixture_complete(11, false);
  lie_job_info info = wait_job(first, LIE_FINISH_LENGTH);
  assert(info.prefill_tokens == 4 && info.cached_tokens == 0);
  lie_job_release(first);
  for (unsigned attempt = 0; attempt < 3000 && preparation_fixture_outstanding(); ++attempt)
    pause_short();
  assert(preparation_fixture_outstanding() == 0);

  int32_t ids[] = {0, 11, 3, 4, 5, 6};
  lie_core_request request;
  lie_core_request_init(&request);
  request.kind = LIE_INPUT_TOKENS;
  request.tokens = ids;
  request.token_count = 6;
  request.max_tokens = 1;
  lie_job *second = NULL;
  assert(lie_core_submit(core, &request, &second) == LIE_OK && second);
  wait_submissions(11, 2);
  assert(fake_calls_snapshot().restore == 1);
  assert(fake_calls_snapshot().prefill == 1);
  preparation_fixture_complete(11, false);
  info = wait_job(second, LIE_FINISH_LENGTH);
  assert(info.cached_tokens == 4 && info.prefill_tokens == 2);
  assert(info.prefill_calls == 1 && fake_calls_snapshot().prefill == 2);
  lie_job_release(second);
  lie_core_stop(core);
  wait_state(core, LIE_STOPPED);
  lie_core_destroy(core);
}
static void ready_and_peer(void) {
  preparation_fixture_reset(2, false);
  lie_core *core = start();
  /* The second cold prompt must be able to overtake the first in this control. */
  assert(lie_core_set_schedule_mode(core, LIE_SCHEDULE_FAIR, NULL) == LIE_OK);
  assert(preparation_fixture_polls() == 0);
  lie_job *first = submit(core, 1);
  lie_job *second = submit(core, 2);
  wait_submission(1);
  wait_submission(2);
  assert(fake_calls_snapshot().prefill == 0);
  preparation_fixture_complete(2, false);
  lie_job_info done = wait_job(second, LIE_FINISH_LENGTH);
  assert(done.prefill_calls == 1 && done.prefill_tokens == 4);
  assert(fake_calls_snapshot().prefill == 1);
  preparation_fixture_complete(1, false);
  done = wait_job(first, LIE_FINISH_LENGTH);
  assert(done.prefill_calls == 1 && done.prefill_tokens == 4);
  assert(fake_calls_snapshot().prefill == 2);
  assert(preparation_fixture_polls() > 0);
  lie_job_release(first);
  lie_job_release(second);
  lie_core_stop(core);
  wait_state(core, LIE_STOPPED);
  lie_core_destroy(core);
}
static void unrelated_wake_does_not_poll_preparation(void) {
  preparation_fixture_reset(2, false);
  lie_core *core = start();
  /* Exercise a live FAIR to SWEEP transition while a ticket is pending. */
  assert(lie_core_set_schedule_mode(core, LIE_SCHEDULE_FAIR, NULL) == LIE_OK);
  lie_job *job = submit(core, 15);
  wait_submission(15);
  for (unsigned attempt = 0; attempt < 3000; ++attempt) {
    if (preparation_fixture_polls()) break;
    pause_short();
  }
  assert(preparation_fixture_polls() > 0);
  pause_short();
  unsigned polls = preparation_fixture_polls();
  assert(preparation_fixture_outstanding() == 1);
  uint64_t turns = schedule_snapshot(core).turns;
  assert(lie_core_set_schedule_mode(core, LIE_SCHEDULE_SWEEP, NULL) == LIE_OK);
  for (unsigned attempt = 0; attempt < 3000; ++attempt) {
    if (schedule_snapshot(core).turns > turns) break;
    pause_short();
  }
  assert(schedule_snapshot(core).turns > turns);
  assert(preparation_fixture_polls() == polls);

  preparation_fixture_complete(15, false);
  wait_job(job, LIE_FINISH_LENGTH);
  assert(preparation_fixture_polls() > polls);
  lie_job_release(job);
  lie_core_stop(core);
  wait_state(core, LIE_STOPPED);
  lie_core_destroy(core);
}
static void cancel_and_drain(void) {
  preparation_fixture_reset(2, false);
  lie_core *core = start();
  lie_job *job = submit(core, 3);
  wait_submission(3);
  lie_job_cancel(job);
  lie_job_info done = wait_job(job, LIE_FINISH_CANCEL);
  assert(done.prefill_calls == 0 && fake_calls_snapshot().prefill == 0);
  assert(preparation_fixture_outstanding() == 1);
  lie_job_release(job);
  lie_core_stop(core);
  for (unsigned attempt = 0; attempt < 20; ++attempt) pause_short();
  lie_core_info current = {0};
  lie_core_snapshot(core, &current);
  assert(current.state != LIE_STOPPED);
  preparation_fixture_complete(3, false);
  wait_state(core, LIE_STOPPED);
  assert(preparation_fixture_outstanding() == 0);
  lie_core_destroy(core);
}
static void cancel_and_release_failure(void) {
  preparation_fixture_reset(2, false);
  preparation_fixture_fail_release(true);
  lie_core *core = start();
  lie_job *job = submit(core, 14);
  wait_submission(14);
  lie_job_cancel(job);
  lie_job_info done = wait_job(job, LIE_FINISH_BACKEND);
  assert(strstr(done.error, "cancelled; preparation release: "));
  assert(strstr(done.error, "synthetic_preparation_release_failure"));
  lie_core_info state = wait_state(core, LIE_FAILED);
  assert(strstr(state.error, "cancelled; preparation release: "));
  assert(preparation_fixture_outstanding() == 1);
  lie_job_release(job);
  lie_core_stop(core);
  preparation_fixture_complete(14, false);
  wait_state(core, LIE_STOPPED);
  assert(preparation_fixture_outstanding() == 0);
  lie_core_destroy(core);
}
static void prefill_and_release_failures_keep_both_causes(void) {
  preparation_fixture_reset(2, false);
  preparation_fixture_fail_release(true);
  lie_core *core = start();
  int32_t ids[] = {7, 11, 3, 4};
  lie_core_request request;
  lie_core_request_init(&request);
  request.kind = LIE_INPUT_TOKENS;
  request.tokens = ids;
  request.token_count = 4;
  request.max_tokens = 1;
  lie_job *job = NULL;
  assert(lie_core_submit(core, &request, &job) == LIE_OK && job);
  wait_submission(11);
  preparation_fixture_complete(11, false);
  lie_job_info done = wait_job(job, LIE_FINISH_BACKEND);
  assert(strstr(done.error, "synthetic_prefill_failure; preparation release: "));
  assert(strstr(done.error, "synthetic_preparation_release_failure"));
  assert(strstr(wait_state(core, LIE_FAILED).error, "synthetic_prefill_failure"));
  lie_job_release(job);
  lie_core_stop(core);
  wait_state(core, LIE_STOPPED);
  lie_core_destroy(core);

  preparation_fixture_reset(2, true);
  preparation_fixture_fail_release(true);
  core = start();
  job = submit(core, 6);
  wait_submission(6);
  preparation_fixture_complete(6, false);
  done = wait_job(job, LIE_FINISH_BACKEND);
  assert(strstr(done.error, "stale prepared input fixture; preparation release: "));
  assert(strstr(done.error, "synthetic_preparation_release_failure"));
  lie_job_release(job);
  lie_core_stop(core);
  wait_state(core, LIE_STOPPED);
  lie_core_destroy(core);
}
static void capacity_and_failure(void) {
  preparation_fixture_reset(1, false);
  lie_core *core = start();
  /* The provider capacity must be the constraint in this test. */
  assert(lie_core_set_schedule_mode(core, LIE_SCHEDULE_FAIR, NULL) == LIE_OK);
  lie_job *first = submit(core, 4);
  lie_job *second = submit(core, 5);
  wait_submission(4);
  for (unsigned attempt = 0; attempt < 20; ++attempt) pause_short();
  assert(preparation_fixture_submitted(5) == 0);
  preparation_fixture_complete(4, false);
  wait_job(first, LIE_FINISH_LENGTH);
  wait_submission(5);
  preparation_fixture_complete(5, false);
  wait_job(second, LIE_FINISH_LENGTH);
  lie_job_release(first);
  lie_job_release(second);
  lie_core_stop(core);
  wait_state(core, LIE_STOPPED);
  lie_core_destroy(core);

  preparation_fixture_reset(2, true);
  core = start();
  lie_job *stale = submit(core, 6);
  wait_submission(6);
  preparation_fixture_complete(6, false);
  wait_job(stale, LIE_FINISH_BACKEND);
  wait_state(core, LIE_FAILED);
  assert(fake_calls_snapshot().prefill == 0);
  lie_job_release(stale);
  lie_core_stop(core);
  wait_state(core, LIE_STOPPED);
  lie_core_destroy(core);
}
static void cancelled_late_io_error(void) {
  preparation_fixture_reset(2, false);
  lie_core *core = start();
  lie_job *job = submit(core, 7);
  wait_submission(7);
  lie_job_cancel(job);
  wait_job(job, LIE_FINISH_CANCEL);
  lie_job_release(job);
  preparation_fixture_complete(7, true);
  wait_state(core, LIE_FAILED);
  lie_core_stop(core);
  wait_state(core, LIE_STOPPED);
  assert(preparation_fixture_outstanding() == 0);
  lie_core_destroy(core);
}
static void late_io_error_drains_remaining_peer(void) {
  preparation_fixture_reset(2, false);
  lie_core *core = start();
  assert(lie_core_set_schedule_mode(core, LIE_SCHEDULE_FAIR, NULL) == LIE_OK);
  lie_job *failed = submit(core, 12);
  lie_job *peer = submit(core, 13);
  wait_submission(12);
  wait_submission(13);
  lie_job_cancel(failed);
  wait_job(failed, LIE_FINISH_CANCEL);
  lie_job_release(failed);

  preparation_fixture_complete(12, true);
  wait_state(core, LIE_FAILED);
  wait_job(peer, LIE_FINISH_BACKEND);
  assert(preparation_fixture_outstanding() == 1);
  lie_core_stop(core);
  lie_core_info current = {0};
  lie_core_snapshot(core, &current);
  assert(current.state != LIE_STOPPED);
  preparation_fixture_complete(13, false);
  wait_state(core, LIE_STOPPED);
  assert(preparation_fixture_outstanding() == 0);
  lie_job_release(peer);
  lie_core_destroy(core);
}
static void shutdown_capture_releases_pending(void) {
  preparation_fixture_reset(2, false);
  lie_core_options options;
  lie_core_options_init(&options);
  options.model_path = ":fixture:";
  options.context = 128;
  options.chunk = 2;
  options.max_active = 1;
  options.prefix_cache_bytes = 1024u * 1024u;
  options.cache_policy.enabled = true;
  options.cache_policy.capture_finish = true;
  options.cache_policy.min_tokens = 2;
  lie_core *core = lie_core_create(&options);
  assert(core);
  wait_state(core, LIE_READY);
  lie_job *job = submit(core, 8);
  wait_submission(8);
  preparation_fixture_complete(8, false);
  for (unsigned attempt = 0; attempt < 3000; ++attempt) {
    if (preparation_fixture_submitted(8) == 2) break;
    pause_short();
  }
  assert(preparation_fixture_submitted(8) == 2);
  lie_core_stop(core);
  for (unsigned attempt = 0; attempt < 3000; ++attempt) {
    if (preparation_fixture_released(8)) break;
    pause_short();
  }
  assert(preparation_fixture_released(8));
  assert(preparation_fixture_outstanding() == 1);
  preparation_fixture_complete(8, false);
  wait_state(core, LIE_STOPPED);
  lie_job_info info = wait_job(job, LIE_FINISH_CANCEL);
  assert(info.prefill_calls == 1 && info.prefill_tokens == 2);
  lie_job_release(job);
  lie_core_destroy(core);
}
static void matching_next_chunk_lookahead(void) {
  preparation_fixture_reset(2, false);
  preparation_fixture_lookahead(true);
  lie_core *core = start_chunk(2);
  lie_job *job = submit(core, 9);
  wait_submission(9);
  preparation_fixture_complete(9, false);
  lie_job_info done = wait_job(job, LIE_FINISH_LENGTH);
  assert(done.prefill_calls == 2 && done.prefill_tokens == 4);
  assert(preparation_fixture_hints(9) == 1);
  assert(preparation_fixture_promotions(9) == 1);
  assert(preparation_fixture_submitted(9) == 2);
  lie_job_release(job);
  lie_core_stop(core);
  wait_state(core, LIE_STOPPED);
  lie_core_destroy(core);
}
static void pending_bind_preserves_next_chunk_lookahead(void) {
  preparation_fixture_reset(2, false);
  preparation_fixture_deferred_binding();
  preparation_fixture_lookahead(true);
  lie_core *core = start_chunk(2);
  lie_job *job = submit(core, 12);
  wait_submissions(12, 2);
  assert(preparation_fixture_forward_waiting());
  preparation_fixture_complete(12, false);
  lie_job_info done = wait_job(job, LIE_FINISH_LENGTH);
  assert(done.prefill_calls == 2 && done.prefill_tokens == 4);
  assert(preparation_fixture_hints(12) == 1);
  assert(preparation_fixture_promotions(12) == 1);
  lie_job_release(job);
  lie_core_stop(core);
  wait_state(core, LIE_STOPPED);
  lie_core_destroy(core);
}
/* The next cold prompt cannot submit preparation until the active owner
 * releases the whole prompt. It must not suppress the owner's own hint. */
static void cold_peer_with_lookahead(unsigned capacity) {
  preparation_fixture_reset(capacity, false);
  preparation_fixture_lookahead(true);
  lie_core *core = start_chunk(2);
  assert(schedule_snapshot(core).mode == LIE_SCHEDULE_COLD_EXCLUSIVE);
  lie_job *first = submit(core, 13);
  wait_submission(13);
  lie_job *second = submit(core, 14);
  assert(!preparation_fixture_submitted(14));
  preparation_fixture_complete(13, false);
  wait_submissions(13, 2);
  assert(preparation_fixture_hint_attempts(13) == 1);
  if (capacity == 1) {
    assert(!preparation_fixture_submitted(14));
    preparation_fixture_complete(13, false);
  }
  lie_job_info done = wait_job(first, LIE_FINISH_LENGTH);
  assert(done.prefill_calls == 2 && done.prefill_tokens == 4);
  assert(preparation_fixture_hints(13) == (capacity > 1));
  assert(preparation_fixture_promotions(13) == (capacity > 1));
  wait_submission(14);
  preparation_fixture_complete(14, false);
  wait_submissions(14, 2);
  if (capacity == 1) preparation_fixture_complete(14, false);
  done = wait_job(second, LIE_FINISH_LENGTH);
  assert(done.prefill_calls == 2 && done.prefill_tokens == 4);
  assert(preparation_fixture_promotions(14) == (capacity > 1));
  assert(!preparation_fixture_outstanding());
  lie_job_release(first);
  lie_job_release(second);
  lie_core_stop(core);
  wait_state(core, LIE_STOPPED);
  lie_core_destroy(core);
}
static void cancelled_lookahead_drains(bool cold_peer) {
  preparation_fixture_reset(2, false);
  preparation_fixture_lookahead(false);
  preparation_fixture_hold_forward(true);
  lie_core *core = start_chunk(2);
  if (cold_peer)
    assert(lie_core_set_schedule_mode(core, LIE_SCHEDULE_COLD_EXCLUSIVE, NULL) ==
           LIE_OK);
  lie_job *job = submit(core, 10);
  wait_submission(10);
  lie_job *peer = cold_peer ? submit(core, 11) : NULL;
  preparation_fixture_complete(10, false);
  for (unsigned attempt = 0; attempt < 3000; ++attempt) {
    if (preparation_fixture_forward_waiting()) break;
    pause_short();
  }
  assert(preparation_fixture_forward_waiting());
  assert(preparation_fixture_hints(10) == 1);
  if (peer) {
    assert(!preparation_fixture_submitted(11));
    lie_job_cancel(peer);
  }
  lie_job_cancel(job);
  preparation_fixture_hold_forward(false);
  lie_job_info done = wait_job(job, LIE_FINISH_CANCEL);
  if (peer) {
    assert(wait_job(peer, LIE_FINISH_CANCEL).prefill_calls == 0);
    assert(!preparation_fixture_submitted(11));
    lie_job_release(peer);
  }
  /* The in-flight fixture prefill observes cancellation and accepts no rows. */
  assert(done.prefill_calls == 1 && done.prefill_tokens == 0);
  assert(preparation_fixture_promotions(10) == 0);
  assert(preparation_fixture_outstanding() == 1);
  lie_job_release(job);
  lie_core_stop(core);
  lie_core_info state = {0};
  lie_core_snapshot(core, &state);
  assert(state.state != LIE_STOPPED);
  preparation_fixture_complete(10, false);
  wait_state(core, LIE_STOPPED);
  assert(preparation_fixture_outstanding() == 0);
  lie_core_destroy(core);
}
int main(void) {
  deferred_binding_waits_at_data_dependency();
  cache_restore_then_prepare_suffix();
  ready_and_peer();
  unrelated_wake_does_not_poll_preparation();
  cancel_and_drain();
  cancel_and_release_failure();
  prefill_and_release_failures_keep_both_causes();
  capacity_and_failure();
  cancelled_late_io_error();
  late_io_error_drains_remaining_peer();
  shutdown_capture_releases_pending();
  matching_next_chunk_lookahead();
  pending_bind_preserves_next_chunk_lookahead();
  cold_peer_with_lookahead(2);
  cold_peer_with_lookahead(1);
  cancelled_lookahead_drains(false);
  cancelled_lookahead_drains(true);
  puts("Core preparation owner readiness and retirement: PASS (NOT-INFERENCE)");
}
