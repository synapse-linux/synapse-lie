/* SPDX-License-Identifier: MIT */
#include "lie/token_loop.h"
#include <errno.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
struct lie_loop_detector {
  lie_loop_options options;
  lie_loop_report report;
  uint64_t epoch;
  struct {
    int32_t token;
    uint32_t matches; /* Consecutive matches for period (slot index + 1). */
  } slots[];
};
void lie_loop_options_init(lie_loop_options *o) {
  if (o)
    *o = (lie_loop_options){
        LIE_TOKEN_LOOP_ABI, sizeof(*o), LIE_LOOP_REPORT, 256, 4, 128};
}
void lie_loop_report_init(lie_loop_report *r) {
  if (r)
    *r = (lie_loop_report){.abi_version = LIE_TOKEN_LOOP_ABI,
                           .struct_bytes = sizeof(*r)};
}
void lie_loop_info_init(lie_loop_info *i) {
  if (!i)
    return;
  *i = (lie_loop_info){.abi_version = LIE_TOKEN_LOOP_INFO_ABI,
                       .struct_bytes = sizeof(*i)};
  lie_loop_options_init(&i->policy);
  lie_loop_report_init(&i->last);
}
bool lie_loop_options_valid(const lie_loop_options *o) {
  return o && o->abi_version == LIE_TOKEN_LOOP_ABI &&
         o->struct_bytes == sizeof(*o) && o->mode >= LIE_LOOP_OFF &&
         o->mode <= LIE_LOOP_CLOSE_REASONING && o->max_period >= 1 &&
         o->max_period <= LIE_TOKEN_LOOP_MAX_PERIOD &&
         o->min_repetitions >= 2 && o->min_repetitions <= 65536 &&
         o->min_tokens >= 2 && o->min_tokens <= 1048576;
}
const char *lie_loop_mode_name(lie_loop_mode mode) {
  switch (mode) {
    case LIE_LOOP_OFF: return "off";
    case LIE_LOOP_REPORT: return "report";
    case LIE_LOOP_STOP: return "stop";
    case LIE_LOOP_CLOSE_REASONING: return "close-reasoning";
  }
  return "unknown";
}
int lie_loop_option_set(lie_loop_options *o, const char *name, const char *value) {
  if (!name) return 0;
  if (!strcmp(name, "--loop-detection")) {
    if (!o || !value) return -1;
    if (!strcmp(value, "off")) o->mode = LIE_LOOP_OFF;
    else if (!strcmp(value, "report")) o->mode = LIE_LOOP_REPORT;
    else if (!strcmp(value, "stop")) o->mode = LIE_LOOP_STOP;
    else if (!strcmp(value, "close-reasoning")) o->mode = LIE_LOOP_CLOSE_REASONING;
    else return -1;
    return 1;
  }
  uint32_t *field = NULL;
  unsigned long minimum = 2, maximum = 1048576;
  if (!strcmp(name, "--loop-max-period")) {
    if (o) field = &o->max_period;
    minimum = 1; maximum = LIE_TOKEN_LOOP_MAX_PERIOD;
  } else if (!strcmp(name, "--loop-min-repeats")) {
    if (o) field = &o->min_repetitions;
    maximum = 65536;
  } else if (!strcmp(name, "--loop-min-tokens")) {
    if (o) field = &o->min_tokens;
  } else return 0;
  if (!field || !value || !*value) return -1;
  char *end = NULL;
  errno = 0;
  unsigned long parsed = strtoul(value, &end, 10);
  if (errno || *end || parsed < minimum || parsed > maximum) return -1;
  *field = (uint32_t)parsed;
  return 1;
}
lie_loop_detector *lie_loop_detector_create(const lie_loop_options *o) {
  if (!lie_loop_options_valid(o))
    return NULL;
  lie_loop_detector *d = calloc(1, sizeof(*d) + o->max_period * sizeof(d->slots[0]));
  if (d) {
    d->options = *o;
    lie_loop_report_init(&d->report);
  }
  return d;
}
void lie_loop_detector_destroy(lie_loop_detector *d) { free(d); }
bool lie_loop_detector_feed(lie_loop_detector *d, int32_t token,
                            bool reasoning) {
  if (!d || d->options.mode == LIE_LOOP_OFF || token < 0 ||
      d->report.observed_tokens == UINT64_MAX)
    return false;
  lie_loop_report *r = &d->report;
  const uint64_t at = r->observed_tokens++;
  const uint32_t cap = d->options.max_period;
  const uint32_t head = (uint32_t)(at % cap);
  if (r->active) {
    if (d->slots[(at - r->period_tokens) % cap].token == token) {
      r->end_offset = at + 1;
      uint64_t count = (r->end_offset - r->start_offset) / r->period_tokens;
      r->repetitions = count > UINT32_MAX ? UINT32_MAX : (uint32_t)count;
      d->slots[head].token = token;
      return false;
    }
    r->active = false;
    d->epoch = at;
    memset(d->slots, 0, cap * sizeof(d->slots[0]));
  }
  bool hit = false;
  uint32_t prior = head;
  const uint32_t periods = at - d->epoch < cap ? (uint32_t)(at - d->epoch) : cap;
  for (uint32_t period = 1; period <= periods; ++period) {
    prior = (prior ? prior : cap) - 1;
    uint32_t *m = &d->slots[period - 1].matches;
    if (d->slots[prior].token == token) {
      if (*m < UINT32_MAX)
        ++*m;
    } else
      *m = 0;
    const uint64_t span = (uint64_t)*m + period;
    if (span >= (uint64_t)period * d->options.min_repetitions &&
        span >= d->options.min_tokens) {
      ++r->episodes;
      r->start_offset = at + 1 - span;
      r->detected_at = r->end_offset = at + 1;
      r->period_tokens = period;
      r->repetitions = (uint32_t)(span / period);
      r->active = true;
      r->reasoning = reasoning;
      hit = true;
      break;
    }
  }
  d->slots[head].token = token;
  return hit;
}
bool lie_loop_detector_snapshot(const lie_loop_detector *d,
                                lie_loop_report *r) {
  if (!d || !r || r->abi_version != LIE_TOKEN_LOOP_ABI ||
      r->struct_bytes != sizeof(*r))
    return false;
  *r = d->report;
  return true;
}
