/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_REPLAY_H
#define LIE_HTTP_OPENAI_REPLAY_H
#include "lie/events.h"
#include "lie/records.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* This state belongs to one replaying HTTP connection. The event points to
 * that connection's existing event slot. It owns no record, event payload or
 * output string; the caller releases each returned string. */
typedef struct {
  size_t index, tool_start_count;
  uint64_t sequence;
  bool started, text_started, reasoning_started;
  lie_event *event;
} lie_http_replay_state;

typedef enum {
  LIE_HTTP_REPLAY_WAIT,
  LIE_HTTP_REPLAY_CHUNK,
  LIE_HTTP_REPLAY_ERROR
} lie_http_replay_status;

typedef struct {
  lie_http_replay_status status;
  char *owned;
  bool terminal;
} lie_http_replay_result;

lie_http_replay_result lie_http_replay_next(lie_http_replay_state *state,
                                             lie_record *record,
                                             const char *model_id);
#endif
