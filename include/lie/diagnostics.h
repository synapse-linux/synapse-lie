/* SPDX-License-Identifier: MIT */
#ifndef LIE_DIAGNOSTICS_H
#define LIE_DIAGNOSTICS_H
#include "lie/throughput.h"
#define LIE_DIAGNOSTICS_ABI 3u
#define LIE_DIAGNOSTICS_PREFILL_BUCKETS 4u
/* Opt-in owner observations, independent of HTTP. Completed calls use the same
 * clocks as throughput. Owner-other includes preparation, rendering and any
 * unclassified owner work; it is NOT a CPU-only or pure scheduler measurement.
 * Decode gaps are per-job end-to-next-begin intervals. Other-service and output
 * blocking may overlap within those gaps; do not add/subtract them as partitions.
 * Concurrent per-job gaps/blocking overlap; owner times are counted only once. */
typedef struct {
    uint32_t abi_version, struct_bytes;
    bool enabled, valid, host_cpu_valid;
    uint64_t owner_turns, owner_ns, owner_other_ns;
    /* Thread CPU time: opt-in, no device synchronization. Categories are
     * independent observations, not an additive partition of owner_cpu_ns. */
    uint64_t owner_cpu_turns, owner_cpu_ns;
    uint64_t owner_snapshot_cpu_ns, owner_prepare_cpu_ns;
    uint64_t owner_steering_cpu_ns, owner_slot_scan_cpu_ns;
    uint64_t owner_store_cpu_ns;
    uint64_t poll_active_ns, poll_idle_ns;
    uint64_t decode_gaps, decode_gap_ns, gap_other_service_ns;
    uint64_t blocked_intervals, blocked_ns;
    lie_phase_throughput prefill, decode, restore, capture;
    /* New input tokens/call: 1..32, 33..128, 129..512, >=513. */
    lie_phase_throughput prefill_sizes[LIE_DIAGNOSTICS_PREFILL_BUCKETS];
    uint32_t last_prefill_tokens, last_prefill_context, last_prefill_cached;
    uint32_t last_prefill_chunk;
    /* Exact configured chunk size versus a shorter call, regardless of the
     * reason for that boundary. Same completed-call ledger as prefill_sizes. */
    lie_phase_throughput prefill_shapes[2]; /* full chunk, remainder */
    uint64_t last_prefill_job;
} lie_diagnostics_info;
#ifdef __cplusplus
extern "C" {
#endif
void lie_diagnostics_info_init(lie_diagnostics_info *);
#ifdef __cplusplus
}
#endif
#endif
