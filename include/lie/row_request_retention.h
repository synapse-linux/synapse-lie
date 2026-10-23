/* SPDX-License-Identifier: MIT */
#ifndef LIE_ROW_REQUEST_RETENTION_H
#define LIE_ROW_REQUEST_RETENTION_H
#include "lie/row_stage.h"

/* Private qualification API, not a product default or a KV-cache policy.
 * An explicitly selected request may retain missed encoded rows below
 * row_end. Every row may still hit the cache; every miss is read and decoded
 * normally. Zero means native publication. Phase/context/model selection
 * belongs to the caller's C17 model owner, not to an I/O worker. */
#if defined(LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC) && LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    uint64_t bounded_requests, published_rows, bypassed_rows;
} lie_row_request_retention_info;
/* Read-only limit validation; no allocation, policy mutation or I/O. */
lie_row_status lie_row_reader_retention_limit(const lie_row_reader *, uint64_t row_end);
/* Same ownership/refusal contract as submit. Copies row_end into this ticket
 * before dispatch; changing another request never changes issued work. */
lie_row_status lie_row_reader_submit_retained(lie_row_reader *, const uint32_t *, size_t,
    float *, size_t capacity, lie_row_priority, uint64_t tag, uint64_t row_end,
    lie_row_ticket *);
lie_row_status lie_row_reader_retention_describe(lie_row_reader *, lie_row_request_retention_info *);
/* Same immutable key, row-vector, reservation and lifetime contract as the
 * ordinary stage submit. No new slot, worker, lock or live policy setter. */
lie_row_status lie_row_stage_submit_retained(lie_row_stage *, const lie_row_stage_key *,
    const uint32_t *, size_t count, uint64_t row_end, lie_row_ticket *);
#ifdef __cplusplus
}
#endif
#endif
#endif
