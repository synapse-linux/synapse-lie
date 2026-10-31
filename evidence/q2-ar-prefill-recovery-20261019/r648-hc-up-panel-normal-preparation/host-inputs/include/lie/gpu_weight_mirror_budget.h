/* SPDX-License-Identifier: MIT */
#ifndef LIE_GPU_WEIGHT_MIRROR_BUDGET_H
#define LIE_GPU_WEIGHT_MIRROR_BUDGET_H
#include "lie/memory_live.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    uint64_t device_free, host_total, host_available;
    uint64_t session_bytes, deferred_scratch, mirror_bytes;
    uint32_t sessions;
} lie_gpu_weight_mirror_memory;
typedef struct {
    uint64_t mirror_bytes, future_session_bytes, deferred_scratch;
    uint64_t reserve_bytes, available_bytes;
} lie_gpu_weight_mirror_budget;
/* Immutable mirrors coexist with original weights, all future sessions and
 * deferred scratch. Reuses the existing integrated-host reserve calculation;
 * unknown memory or insufficient headroom refuses before allocation. */
lie_status lie_gpu_weight_mirror_budget_make(const lie_gpu_weight_mirror_memory *,
    lie_gpu_weight_mirror_budget *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
