/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_TELEMETRY_STATE_H
#define LIE_HTTP_TELEMETRY_STATE_H
/* Reactor-owned observations and metric handles. Only the HTTP telemetry
 * module interprets snapshots; transport retains its registry lifetime. */
#include "lie/metrics.h"
#include "lie/worker.h"
#include <stdbool.h>
#include <stdint.h>
typedef struct lie_http_telemetry_state {
  lie_meter uptime, ready, connections_meter, rejected, tokens, http[3][3];
  lie_meter rejected_capacity, rejected_invalid, tool_errors, reasoning_tokens;
  lie_meter reasoning_diagnostics[4];
  lie_meter phase_tokens[2], phase_duration[2], phase_mean[2], phase_chunk[2];
  lie_meter preparation_scope, preparation_active;
  lie_meter preparation_available, preparation_valid, preparation_io, preparation_tickets;
  lie_meter preparation_bytes[4], preparation_memory[4], preparation_wait;
  lie_preparation_info preparation_seen;
  uint64_t preparation_last_ns;
  lie_meter diagnostic_time[8], diagnostic_host_cpu[6], diagnostic_bucket[4][3];
  lie_meter diagnostic_enabled, diagnostic_valid, diagnostic_host_cpu_valid;
  lie_meter loop_counters[6], loop_last[3];
  lie_meter completion_counters[6], diagnostic_shape[2][3];
  uint64_t generated_seen, reasoning_seen, reasoning_diagnostics_seen[4];
  uint64_t debug_calls[2], debug_last_ns, settled_seen;
  uint64_t pipeline_last_ns, pipeline_calls;
  bool debug_timings, debug_pipeline, diagnostics_enabled;
  bool debug_loops, debug_completions;
  lie_throughput_info throughput_seen;
  lie_diagnostics_info diagnostics_seen;
  lie_loop_info loops_seen;
  lie_completion_info completions_seen;
} lie_http_telemetry_state;

/* Registration and runtime projection share one metric-label vocabulary. */
extern const char *const lie_http_pipeline_phase_names[8];
extern const char *const lie_http_host_cpu_phase_names[6];
extern const char *const lie_http_diagnostic_buckets[4];
extern const char *const lie_http_diagnostic_shapes[2];
extern const char *const lie_http_completion_kinds[6];
#endif
