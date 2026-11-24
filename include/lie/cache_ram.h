/* SPDX-License-Identifier: MIT */
#ifndef LIE_CACHE_RAM_H
#define LIE_CACHE_RAM_H
#include <stdbool.h>
#include <stdint.h>
/* AUTO is a request, never an admitted allocation budget. Zero is explicit off. */
#define LIE_CACHE_RAM_AUTO UINT64_MAX
typedef enum {
    LIE_CACHE_RAM_OFF, LIE_CACHE_RAM_EXPLICIT, LIE_CACHE_RAM_WAITING,
    LIE_CACHE_RAM_SIZED, LIE_CACHE_RAM_PRESSURE, LIE_CACHE_RAM_UNKNOWN,
    LIE_CACHE_RAM_UNSUPPORTED, LIE_CACHE_RAM_OVERFLOW
} lie_cache_ram_status;
typedef struct {
    uint64_t desired_bytes, budget_bytes;
    lie_cache_ram_status status;
} lie_cache_ram_budget;
/* Pure, model-neutral arithmetic. Three complete states per admitted session:
 * reusable prompt, completed history and capture/restore workspace. Demand is
 * the largest observed COMPLETE state, not a guessed bytes/token multiplier.
 * host_room includes reclaimable owned states and excludes the host reserve.
 * No allocation, memory probe, model call or provider mutation occurs. */
lie_cache_ram_budget lie_cache_ram_resolve(uint64_t state_bytes,
    uint32_t sessions,uint64_t host_room,bool host_known);
/* Shared locale-neutral option parser: auto or integer MiB in 0..1048576.
 * An invalid value preserves the destination. */
bool lie_cache_ram_parse_mb(const char *,uint64_t *);
const char *lie_cache_ram_status_name(lie_cache_ram_status);
#endif
