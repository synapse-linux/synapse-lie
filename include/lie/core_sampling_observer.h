/* SPDX-License-Identifier: MIT */
#ifndef LIE_CORE_SAMPLING_OBSERVER_H
#define LIE_CORE_SAMPLING_OBSERVER_H
#include "lie/core.h"
#include "lie/sampling_observer.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CORE_SAMPLING_OBSERVER_ABI 1u
/* Source callback ceiling, independent of serialized trace record limits. */
#define LIE_CORE_SAMPLING_MAX_EVENTS (16u * 1024u * 1024u)
typedef enum {
  LIE_CORE_SAMPLING_BEGIN = 1,
  LIE_CORE_SAMPLING_DECISION,
  LIE_CORE_SAMPLING_MISSED,
  LIE_CORE_SAMPLING_END
} lie_core_sampling_kind;
typedef struct {
  uint32_t abi_version, struct_bytes;
  lie_core_sampling_kind kind;
  uint64_t job_id;
  const char *output_identity; /* Immutable private correlation, not client text. */
  uint32_t position_before, reserved_tokens;
  bool reasoning_before, forced;
  lie_status status;
  const lie_sampling_observation *decision;
  const lie_sampling_scope_controls *controls;
  const lie_mtp_outcome *outcome; /* Executor-cycle END, not request retirement. */
} lie_core_sampling_event;
typedef struct {
  uint32_t abi_version, struct_bytes;
  uint64_t max_events;
  void (*observe)(void *, const lie_core_sampling_event *);
  void *context;
} lie_core_sampling_observer;
typedef struct {
  uint32_t abi_version, struct_bytes;
  uint64_t revision, delivered_events, missed_events, scopes, incomplete_scopes;
  uint32_t enabled, capture_failed;
  lie_status last_scope_status, last_operation_status;
} lie_core_sampling_info;
/* Explicit owner diagnostics shared by every core client. Install/clear only
 * with no admitted/preparing/executing jobs. A non-NULL configuration starts
 * a fresh revision and clears counters; NULL disables while preserving them.
 * The copied callback/context must outlive all admitted jobs or core shutdown.
 * Callbacks are nonthrowing and synchronous on the device-owner thread. They
 * may copy borrowed metadata or write a bounded owner-only trace; they must
 * not retain pointers, submit/cancel work or enter executor APIs. A writer's
 * own I/O failure must be retained separately. Reaching max_events marks
 * capture incomplete without changing inference, output or task outcomes.
 * Unsupported capture executes ordinary inference once and records an
 * incomplete scope. No diagnostic fallback retries an executed operation.
 * Timings include diagnostic overhead and cannot qualify throughput. */
lie_status lie_core_sampling_observer_configure(lie_core *,
    const lie_core_sampling_observer *, lie_error *);
/* Observe only batches containing a selected job with no published output.
 * Mixed batches are observed intact, including their continuing rows. Source
 * counters cover observed batches only. Configuration lifetime is as above. */
lie_status lie_core_sampling_observer_configure_initial(lie_core *,
    const lie_core_sampling_observer *, lie_error *);
lie_status lie_core_sampling_observer_snapshot(lie_core *,
    lie_core_sampling_info *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
