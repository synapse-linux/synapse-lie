/* SPDX-License-Identifier: MIT */
#include "lie/token_loop.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static lie_loop_report snapshot(lie_loop_detector *d) {
  lie_loop_report r;
  lie_loop_report_init(&r);
  assert(lie_loop_detector_snapshot(d, &r));
  return r;
}
static void periodic(unsigned period) {
  lie_loop_options o;
  lie_loop_options_init(&o);
  o.max_period = LIE_TOKEN_LOOP_MAX_PERIOD;
  lie_loop_detector *d = lie_loop_detector_create(&o);
  assert(d);
  unsigned threshold = period * o.min_repetitions;
  if (threshold < o.min_tokens)
    threshold = o.min_tokens;
  for (unsigned k = 0; k < threshold + period * 3; ++k) {
    bool hit = lie_loop_detector_feed(d, (int32_t)(k % period), true);
    assert(hit == (k + 1 == threshold));
  }
  lie_loop_report r = snapshot(d);
  assert(r.episodes == 1 && r.active && r.reasoning && r.start_offset == 0 &&
         r.period_tokens == period);
  assert(r.detected_at == threshold &&
         r.repetitions == (threshold + period * 3) / period);
  assert(!lie_loop_detector_feed(d, 100000, false));
  assert(!snapshot(d).active);
  unsigned start = threshold + period * 3 + 1;
  for (unsigned k = 0; k < 128; ++k)
    assert(lie_loop_detector_feed(d, (int32_t)(2000 + k % 2), false) ==
           (k == 127));
  r = snapshot(d);
  assert(r.episodes == 2 && !r.reasoning && r.period_tokens == 2 &&
         r.start_offset == start);
  lie_loop_detector_destroy(d);
}
int main(void) {
  unsigned periods[] = {1, 2, 3, 17, 128, 256, 512, 646, 695, 1594, 2048};
  for (unsigned i = 0; i < sizeof(periods) / sizeof(*periods); ++i)
    periodic(periods[i]);
  lie_loop_options o;
  lie_loop_options_init(&o);
  assert(lie_loop_options_valid(&o));
  assert(lie_loop_option_set(&o, "--unrelated", "1") == 0);
  assert(lie_loop_option_set(&o, "--loop-detection", "stop") == 1 && o.mode == LIE_LOOP_STOP);
  assert(lie_loop_option_set(&o, "--loop-detection", "close-reasoning") == 1 &&
         o.mode == LIE_LOOP_CLOSE_REASONING && !strcmp(lie_loop_mode_name(o.mode),"close-reasoning"));
  assert(lie_loop_option_set(&o, "--loop-max-period", "512") == 1 && o.max_period == 512);
  assert(lie_loop_option_set(&o, "--loop-min-repeats", "2") == 1 && o.min_repetitions == 2);
  assert(lie_loop_option_set(&o, "--loop-min-tokens", "2") == 1 && o.min_tokens == 2);
  assert(lie_loop_option_set(&o, "--loop-detection", "invalid") == -1);
  assert(lie_loop_option_set(&o, "--loop-max-period", "2048") == 1 && o.max_period == 2048);
  assert(lie_loop_option_set(&o, "--loop-max-period", "2049") == -1);
  assert(lie_loop_option_set(&o, "--loop-min-repeats", "1") == -1);
  assert(lie_loop_option_set(&o, "--loop-min-tokens", "-1") == -1);
  assert(lie_loop_options_valid(&o));
  lie_loop_options_init(&o);
  lie_loop_options bad = o;
  bad.max_period = 0;
  assert(!lie_loop_detector_create(&bad));
  bad = o;
  bad.max_period = LIE_TOKEN_LOOP_MAX_PERIOD + 1;
  assert(!lie_loop_options_valid(&bad));
  bad = o;
  bad.min_repetitions = 1;
  assert(!lie_loop_options_valid(&bad));
  bad = o;
  bad.mode = (lie_loop_mode)-1;
  assert(!lie_loop_options_valid(&bad));
  bad = o;
  --bad.struct_bytes;
  assert(!lie_loop_options_valid(&bad));
  lie_loop_detector *d = lie_loop_detector_create(&o);
  assert(d);
  /* A long stream without repeated IDs never flags a loop. */
  for (int32_t k = 0; k < 20000; ++k)
    assert(!lie_loop_detector_feed(d, k, false));
  assert(!snapshot(d).episodes);
  lie_loop_report invalid = {0}, copy = invalid;
  assert(!lie_loop_detector_snapshot(d, &invalid));
  assert(!memcmp(&invalid, &copy, sizeof(copy)));
  assert(!lie_loop_detector_feed(d, -1, false) &&
         snapshot(d).observed_tokens == 20000);
  lie_loop_detector_destroy(d);
  /* Distant repeated blocks are not consecutive repetition. */
  o.max_period = 16;
  d = lie_loop_detector_create(&o);
  assert(d);
  for (unsigned k = 0; k < 1000; ++k)
    assert(!lie_loop_detector_feed(
        d, (k % 128 < 64) ? (int32_t)(k % 64) : (int32_t)k, false));
  lie_loop_detector_destroy(d);
  o.mode = LIE_LOOP_OFF;
  d = lie_loop_detector_create(&o);
  assert(d);
  for (unsigned k = 0; k < 1000; ++k)
    assert(!lie_loop_detector_feed(d, 7, true));
  assert(!snapshot(d).observed_tokens && !snapshot(d).episodes);
  lie_loop_detector_destroy(d);
  puts("PASS: exact token periods, thresholds, harmonics, interruptions, "
       "bounds and disabled scan (CPU only).");
}
