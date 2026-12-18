/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_SERVER_OPTIONS_H
#define LIE_HTTP_SERVER_OPTIONS_H

#include "lie/model_config.h"
#include "lie/records.h"
#include "lie/sampling_trace.h"
#include "lie/worker.h"
#include <stdbool.h>

typedef enum {
  LIE_SAMPLING_ANCHORS_OFF,
  LIE_SAMPLING_ANCHORS_WITH_TRACE,
  LIE_SAMPLING_ANCHORS_ONLY
} lie_sampling_anchor_mode;

typedef struct {
  int port, management_port, timeout_ms;
  const char *host, *management_host, *model_id, *debug_request_dir, *debug_sampling_dir;
  const char *service_instance;
  bool advertise_api;
  bool debug_timings, diagnostics, debug_pipeline, debug_loops;
  bool debug_completions;
  lie_sampling_anchor_mode sampling_anchors;
  lie_sampling_trace_options sampling_trace;
  uint32_t sampling_tokens[LIE_SAMPLING_SELECTION_MAX_TOKENS];
  size_t sampling_token_count;
  lie_loop_options loop_options;
  lie_worker_options options;
  lie_schedule_mode schedule_mode;
  lie_generation_policy generation_policy;
  lie_prefill_options prefill;
  lie_model_config *model_config;
  lie_steering_model_options steering;
  lie_records_options record_options;
} lie_http_server_options;

/* Returns -1 to start serving, otherwise the CLI exit code. All pointers in
 * the result remain borrowed from argv or retained model_config storage. */
int lie_http_server_options_parse(int argc, char **argv,
                                  lie_http_server_options *result);

#endif
