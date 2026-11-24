/* SPDX-License-Identifier: MIT */
#ifndef LIE_EXPERT_STREAM_PLAN_H
#define LIE_EXPERT_STREAM_PLAN_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Shared expert streaming configuration. Validation is not model admission,
 * memory fit, payload I/O, GPU execution or qualification. Product clients
 * parse these options; the common core alone admits model data and owns the
 * service. Numerical executors consume prepared operands, not cache policy. */
typedef enum {
    LIE_EXPERT_TOPOLOGY_UNKNOWN,
    LIE_EXPERT_TOPOLOGY_UNIFIED,
    LIE_EXPERT_TOPOLOGY_DISCRETE
} lie_expert_topology;
typedef enum {
    LIE_EXPERT_RAM_OFF,
    LIE_EXPERT_RAM_AUTO,
    LIE_EXPERT_RAM_BYTES
} lie_expert_ram_mode;
typedef struct {
    uint32_t enabled, cold, cache_experts, full_layers, preload_experts;
    uint32_t specified; /* Private parser presence bits; initialize via init. */
    uint64_t cache_bytes, ram_bytes;
    lie_expert_ram_mode ram_mode;
} lie_expert_stream_options;
void lie_expert_stream_options_init(lie_expert_stream_options *);
/* Exact, data-only option values. Unknown names return LIE_UNSUPPORTED;
 * malformed/duplicate options return LIE_INVALID. Refusal preserves *options.
 * Flags take NULL, not an empty or ignored argument. GB means 2^30 bytes,
 * following the pinned DS4 parser. No environment/file/model access. */
lie_status lie_expert_stream_option(lie_expert_stream_options *,const char *name,
                                   const char *value,lie_error *);
/* Additional retained host expert cache is OPTIONAL / NOT_IMPLEMENTED.
 * Positive RAM requests always refuse; AUTO refuses on DISCRETE and resolves
 * to zero additional cache on UNIFIED. OFF does not remove required staging.
 * A disabled configuration without dependent options does not need topology.
 * This checks configuration only; the caller must separately admit the
 * selected provider's capabilities, geometry and complete resource plan. */
lie_status lie_expert_stream_options_validate(const lie_expert_stream_options *,lie_error *);
lie_status lie_expert_stream_options_check(const lie_expert_stream_options *,
                                          lie_expert_topology,lie_error *);
/* Shared argv cursor: 0 unrelated, 1 consumed, -1 refused with diagnostic.
 * Consumes no argument on refusal. Values and presence use the same parser. */
int lie_expert_stream_cli(lie_expert_stream_options *,int argc,char **argv,int *index,lie_error *);
const char *lie_expert_stream_help(void);
/* Distinguish omitted automatic selection from an explicit full-layers zero. */
int lie_expert_stream_full_layers_set(const lie_expert_stream_options *);
const char *lie_expert_stream_ram_implementation(void);

#define LIE_EXPERT_PRIORITY_ABI 1u
#define LIE_EXPERT_PRIORITY_MAX_SLOTS 1048576u
/* The owner establishes eligibility AFTER protecting every hit in the batch,
 * all leases, pending I/O/copies, prefetch reservations and fixed full layers.
 * used=0 denotes an unused slot. Other values are monotonic logical stamps,
 * not wall-clock timestamps. Counter rollover requires quiescent rebasing. */
typedef struct { uint64_t used; uint32_t eligible; } lie_expert_priority_slot;
typedef struct { uint64_t used; uint32_t slot; } lie_expert_priority_candidate;
typedef struct {
    uint32_t abi_version,struct_bytes,version;
    const char *name;
    /* Pure, bounded, non-reentrant comparator: <0 means evict a before b.
     * Only eligible snapshots reach this function; ties keep the lower slot.
     * No I/O, allocation, GPU work, mutation or priority override is allowed.
     * The rules/context stay immutable and borrowed through owner close.
     * Replacement is at construction, never while entries/leases are live. */
    int (*compare)(const lie_expert_priority_candidate *a,
                   const lie_expert_priority_candidate *b,const void *context);
    const void *context;
} lie_expert_priority_rules;
/* First-release default: pinned DS4 selected-expert least-used-stamp scan,
 * unused slots first, lowest slot on ties. NOT the KV checkpoint utility. */
const lie_expert_priority_rules *lie_expert_priority_default(void);
/* NULL rules selects that default. No eligible slot returns LIE_RESOURCE_LIMIT;
 * no allocation, metadata mutation, eviction or output publication on refusal.
 * This is a policy seam, not a complete cache or a safe lease manager. */
lie_status lie_expert_priority_victim(const lie_expert_priority_rules *,
    const lie_expert_priority_slot *,uint32_t count,uint32_t *slot,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
