/* SPDX-License-Identifier: MIT */
/* Internal HOST diagnostic binding. Not a provider or public runtime ABI. */
#ifndef LIE_TRACE_REPLAY_H
#define LIE_TRACE_REPLAY_H
#include "lie/sampling_observer.h"
typedef enum {
  LIE_TRACE_REPLAY_OK,
  LIE_TRACE_REPLAY_INVALID,
  LIE_TRACE_REPLAY_RESOURCE,
  LIE_TRACE_REPLAY_NUMERIC,
  LIE_TRACE_REPLAY_TOKEN,
  LIE_TRACE_REPLAY_RNG,
  LIE_TRACE_REPLAY_ACCEPTANCE,
  LIE_TRACE_REPLAY_PROPOSAL,
  /* Only range/mask/RNG can be checked locally. The caller must associate the
   * deferred token with a previously replayed rejected verification. */
  LIE_TRACE_REPLAY_DEFERRED
} lie_trace_replay_status;
typedef struct {
  uint32_t token, accepted;
  uint64_t rng;
  double selected_probability;
  uint64_t support_count;
} lie_trace_replay_result;
/* All inputs are immutable borrowed observations. This call owns and releases
 * its workspaces and reconstructed DRY ring; no model, RNG owner, parser,
 * global state or device is touched. Refusal preserves result. */
lie_trace_replay_status lie_trace_replay_decision(size_t vocabulary,
    const lie_sampling_observation *, const lie_sampling_scope_controls *,
    lie_trace_replay_result *);
/* Reject ctypes layout drift before borrowing arrays across the binding. */
size_t lie_trace_replay_layout(size_t *, size_t);
#endif
