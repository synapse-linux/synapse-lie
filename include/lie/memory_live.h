/* SPDX-License-Identifier: MIT */
#ifndef LIE_MEMORY_LIVE_H
#define LIE_MEMORY_LIVE_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_MEMORY_LIVE_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes,has_reserve;
    double reserve_gib;
} lie_memory_live_options;
typedef struct {
    uint64_t device_free_bytes,device_total_bytes,host_total_bytes,host_available_bytes;
    uint64_t reserved_bytes,allocated_bytes;
    uint32_t host_known,integrated;
} lie_memory_live_observation;
typedef struct {
    uint64_t available_bytes,live_bytes,device_reserve_bytes,selected_reserve_bytes;
    uint32_t uses_host;
} lie_memory_live_result;
/* Independent C17 capacity/liveness arithmetic. Default discrete reserve uses
 * binary64 ceil(total/10), host reserve uses integer floor(total/10), both at
 * least 4GiB. Explicit binary64 GiB override must be >=2 and <= total/GiB for
 * each queried memory domain, as in the original capacity module. Live is
 * selected available + reserved - allocated. Unrepresentable uint64 results
 * refuse without modifying outputs; counters do not constitute real loans. */
lie_status lie_memory_live_calculate(const lie_memory_live_options *,const lie_memory_live_observation *,lie_memory_live_result *,lie_error *);
/* Locale-neutral bounded ASCII decimal/exponent option. NULL/whitespace means
 * the default reserve. No environment mutation. Caller may supply the original
 * TENSORFOLD_MEMORY_RESERVE_GIB value. Outputs stay unchanged on errors. */
lie_status lie_memory_live_options_parse(const char *,lie_memory_live_options *,lie_error *);
/* Bounded Linux meminfo parsing, values in kB, last duplicate key wins. Missing
 * keys/malformed rows produce known0/zero values, matching the original read
 * fallback on OSError/ValueError. Valid kernel counters have uint64 bytes;
 * larger counters refuse rather than silently choosing a different domain.
 * Numerical input is nonnegative ASCII decimal, as emitted by /proc/meminfo. */
lie_status lie_memory_live_meminfo(const char *,size_t,uint64_t *,uint64_t *,uint32_t *,lie_error *);
/* Linux adapter: bounded read of /proc/meminfo, no model/GPU/worker. Unreadable
 * data produces known0. A representational resource error preserves outputs. */
lie_status lie_memory_live_read_host(uint64_t *,uint64_t *,uint32_t *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
