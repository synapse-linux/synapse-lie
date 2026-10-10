/* SPDX-License-Identifier: MIT */
#ifndef LIE_CAPACITY_H
#define LIE_CAPACITY_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CAPACITY_ABI 1u
typedef struct {uint64_t resident,staging,mapped;} lie_capacity_weights;
/* Metadata arithmetic only. Borrowed context remains alive through plan and
 * receipt; callbacks must be monotone in slots and perform no payload/device
 * operation. Reserve is added to the logical prompt-plus-reply window. */
typedef lie_status (*lie_capacity_bytes_at)(const void *,uint64_t slots,uint64_t *,lie_error *);
typedef struct {
    uint32_t reserve,minimum_slots;
    const void *context;lie_capacity_bytes_at bytes_at;
} lie_capacity_geometry;
typedef struct {
    uint32_t abi_version,struct_bytes,native_window,explicit_context,has_page_room;
    int64_t requested_context; /* -1: omitted; 0: native; positive: requested. */
    uint64_t budget_bytes,page_room_bytes;
    lie_capacity_weights weights;lie_capacity_geometry geometry;
} lie_capacity_options;
typedef struct {
    lie_capacity_options options;
    uint32_t fitting,largest,resident;
    int32_t mapped_tables_resident; /* -1: unknown/no mapped tables; 0/1 otherwise. */
} lie_capacity_plan;
typedef struct {
    uint32_t native_window,explicit_context,fitting,largest;
    int64_t requested_context;
} lie_capacity_peer;
typedef struct {
    uint32_t native_window,explicit_context,context_window,cache_slots,largest_window,resident_window;
    int64_t requested_context;
    uint64_t budget_bytes,weight_bytes_estimate,loading_bytes_estimate,mapped_table_bytes;
    uint64_t cache_workspace_bytes_estimate,startup_peak_bytes_estimate,serving_peak_bytes_estimate;
    uint64_t total_bytes_estimate,full_mapped_working_set_bytes_estimate;
    int32_t mapped_tables_resident;
} lie_capacity_receipt;
/* Original binary-search fit, mapped-page retention/default selection and
 * largest restart window. Header/geometry callers supply observed budget and
 * optional page room; this core has no model, HTTP, environment or SDK policy.
 * Checked uint64 arithmetic refuses unrepresentable Python integer results.
 * Failure leaves outputs unchanged; no resource is acquired. */
lie_status lie_capacity_make_plan(const lie_capacity_options *,lie_capacity_plan *,lie_error *);
/* NULL peers/count0 selects this plan. Nonempty rank rows must agree on all
 * native/requested/explicit settings. Explicit native overflow/nonfit refuses
 * before resource mutation; fitting and largest use the rank minimum. */
lie_status lie_capacity_choose(const lie_capacity_plan *,const lie_capacity_peer *,uint32_t count,uint32_t *window,uint32_t *largest,lie_error *);
lie_status lie_capacity_get_receipt(const lie_capacity_plan *,uint32_t window,uint32_t largest,lie_capacity_receipt *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
