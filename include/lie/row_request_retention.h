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
typedef struct {
    uint64_t row_end;
    size_t minimum_unique_rows;
} lie_row_retention_hint;
/* Immutable schema/resource observation; no file handle or mutable pointer. */
typedef struct {
    uint64_t rows, submitted;
    uint32_t elements, configured_readers, readers, requests;
    lie_weight_encoding encoding;
    lie_row_io io;
    bool direct;
    size_t cache_slots, cache_payload_bytes, requested_cache_bytes, max_rows, max_owned_bytes;
} lie_row_retention_geometry;
/* Read-only limit validation; no allocation, policy mutation or I/O. */
lie_row_status lie_row_reader_retention_limit(const lie_row_reader *, lie_row_retention_hint);
lie_row_status lie_row_reader_retention_geometry(lie_row_reader *, lie_row_retention_geometry *);
/* Same ownership/refusal contract as submit. Copies row_end into this ticket
 * after native unique-ID planning, only when the minimum is met. No duplicate
 * plan/sort is added. Changing another request never changes issued work. */
lie_row_status lie_row_reader_submit_retained(lie_row_reader *, const uint32_t *, size_t,
    float *, size_t capacity, lie_row_priority, uint64_t tag, lie_row_retention_hint,
    lie_row_ticket *);
lie_row_status lie_row_reader_retention_describe(lie_row_reader *, lie_row_request_retention_info *);
/* Same immutable key, row-vector, reservation and lifetime contract as the
 * ordinary stage submit. No new slot, worker, lock or live policy setter. */
lie_row_status lie_row_stage_submit_retained(lie_row_stage *, const lie_row_stage_key *,
    const uint32_t *, size_t count, lie_row_retention_hint, lie_row_ticket *);
#ifdef __cplusplus
}
#endif
#endif
#endif
