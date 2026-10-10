/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MEMORY_LIVE_H
#define LIE_CUDA_MEMORY_LIVE_H
#include "lie/cuda_memory.h"
#include "lie/memory_live.h"
#ifdef __cplusplus
extern "C" {
#endif
/* The original query order: current CUDA free/total and reserve, bounded host
 * meminfo, logical-device0 integrated property only when host data exists,
 * then selected reserve/available. A failed integrated-property query selects
 * the discrete fallback. Other query/option errors preserve *out. No model,
 * allocation, wait, event, worker or tuning occurs. */
lie_status lie_cuda_memory_available(const lie_memory_live_options *,lie_memory_live_result *,lie_error *);
/* Same original observation, also exposing immutable input counters for the
 * capacity/page-room/discrete staging decision. No second device query or
 * model allocation. Raw and calculated destinations must be disjoint. */
lie_status lie_cuda_memory_available_observation(const lie_memory_live_options *,lie_memory_live_observation *,lie_memory_live_result *,lie_error *);
/* Creator/current-device owner required. Same query followed by global pool
 * reserved/allocated observation. This is available+reserved-allocated, not
 * cudaMemGetInfo alone. Allocation loans/pins are unaffected by observation. */
lie_status lie_cuda_memory_live_snapshot(lie_cuda_memory *,const lie_memory_live_options *,lie_memory_live_result *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
