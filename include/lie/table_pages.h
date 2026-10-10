/* SPDX-License-Identifier: MIT */
#ifndef LIE_TABLE_PAGES_H
#define LIE_TABLE_PAGES_H
#include "lie/weights.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Original HostTable._prefetch uses buffered 16 MiB reads and eight readers.
 * This shared C core accepts arbitrary immutable mapped component ranges;
 * it contains no model, HTTP, CUDA or thread-pool policy. */
#define LIE_TABLE_PREFETCH_READ_BYTES (16u * 1024u * 1024u)
#define LIE_TABLE_PREFETCH_READERS 8u
typedef struct {lie_weight_mapping *mapping;const void *data;size_t bytes;} lie_table_page_range;
typedef struct {uint64_t source_bytes;size_t scratch_bytes;uint32_t jobs,readers;} lie_table_page_sizes;
/* Concrete retained interval is ranges[first .. first+held). first advances
 * only after a successful forward-order munlock. Appended source ABI field:
 * all users must rebuild together; zero initialization is required. */
typedef struct {const lie_table_page_range *ranges;uint32_t count,held,complete,first;} lie_table_page_locks;
/* Metadata-only shape accumulation for admission before mappings exist.
 * Start with a zeroed shape, add each immutable component byte length, then
 * finish once. The resulting envelope equals the mapped-range plan. */
lie_status lie_table_pages_shape_add(lie_table_page_sizes *,size_t,lie_error *);
lie_status lie_table_pages_shape_finish(lie_table_page_sizes *,uint32_t readers,lie_error *);
/* Pure metadata/FD stat checks; no payload read, page fault, allocation or
 * worker. Ranges retain supplied array order. Every range is split at 16 MiB.
 * Scratch includes exact per-job descriptors and one buffer per possible
 * reader, up to min(readers,jobs). It must be aligned to max_align_t. */
lie_status lie_table_pages_plan(const lie_table_page_range *,uint32_t count,uint32_t readers,lie_table_page_sizes *,lie_error *);
/* Blocking I/O-owner primitive, never an inference/HTTP owner call. Supplied
 * dispatcher admits every planned job, invokes each exactly once with at most
 * readers concurrently, and retires every invoked job before returning even
 * on failure. NULL is the explicit one-reader path. Caller scratch and ranges
 * remain exclusive/immutable through completion. No per-job allocation and
 * no CPU model forward. A read error invalidates scratch. */
lie_status lie_table_pages_prefetch(const lie_table_page_range *,uint32_t count,uint32_t readers,void *scratch,size_t,const lie_io_batch *,lie_error *);
/* Original best-effort all-component lock with rollback on refusal. Caller
 * supplies a zero-initialized lock set and retains every range/mapping until
 * unlock completes. Rollback/unlock follows the original forward lock order.
 * A failed rollback preserves the exact still-held suffix in the set and
 * stops before releasing more ranges. Startup eligibility belongs to the
 * engine, not here. Separate component mappings prevent page-rounded unlocks
 * from unlocking a neighboring component's pages in the same virtual view. */
lie_status lie_table_pages_lock(const lie_table_page_range *,uint32_t,lie_table_page_locks *,uint32_t *locked,lie_error *);
lie_status lie_table_pages_unlock(lie_table_page_locks *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
