/* SPDX-License-Identifier: MIT */
#ifndef LIE_THROUGHPUT_H
#define LIE_THROUGHPUT_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_THROUGHPUT_ABI 2u
typedef enum { LIE_TIMING_EXECUTOR_CALLS, LIE_TIMING_PREPARED_PHASES } lie_timing_scope;
/* Completed synchronous executor intervals, excluding queue/client/credit/cache
 * waits. A shared decode batch contributes all confirmed emitted rows and its
 * duration once. These are host call times, not device-only kernel times.
 * The current chunk accumulates at least one second of phase service before
 * the next call starts a new chunk. Snapshotting never resets that window.
 * PREPARED_PHASES instead covers accepted preparation through completed
 * prefill/retirement, including exposed I/O and ready-to-dispatch delay. Its
 * interval union counts overlap once, not as a sum of per-job elapsed times.
 * Counters publish only when the overlapping cohort is fully retired; active
 * exposes ongoing work and rates are unavailable until that boundary. This
 * union can overlap decode and is never serial owner service time. */
typedef struct {
    uint64_t calls, tokens, duration_ns, failed_calls;
    uint64_t chunk_calls, chunk_tokens, chunk_ns;
    bool valid;
    uint32_t scope, active;
} lie_phase_throughput;
typedef struct {
    uint32_t abi_version, struct_bytes;
    lie_phase_throughput prefill, decode;
    uint64_t cached_tokens;
    bool cache_count_valid;
} lie_throughput_info;
void lie_throughput_info_init(lie_throughput_info *);
/* chunk=true selects the current interval; false selects total tokens divided
 * by total service time since core creation. Empty/invalid/zero-time intervals
 * return false without changing output; callers render unavailable explicitly. */
bool lie_throughput_rate(const lie_phase_throughput *, bool chunk, double *);
#ifdef __cplusplus
}
#endif
#endif
