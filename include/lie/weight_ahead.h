/* SPDX-License-Identifier: MIT */
#ifndef LIE_WEIGHT_AHEAD_H
#define LIE_WEIGHT_AHEAD_H
#include "lie/direct_reader.h"
#include "lie/weight_runs.h"
#include "lie/wake.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_weight_ahead lie_weight_ahead;
typedef struct lie_weight_tensor lie_weight_tensor;
/* Preparation only: no model forward is allowed on these workers. open/cut/
 * record run on independent read workers and must support the shared side
 * stream/device. All other callbacks run on the inference creator.
 * open submits one whole-run H2D upload; cut clones an individual GPU extent;
 * record publishes the run's side-stream event. Failure can leave a nonnull
 * packet, retained until source_done proves actual retirement.
 * view enqueues the caller stream's wait and returns a borrowed GPU tensor;
 * it does not synchronize the host. source_done frees the raw upload only
 * after its concrete completion. retire frees cut tensors/events, and retains
 * partial resources on failure. Neither callback may invent completion.
 * plan includes every raw/cut allocation and packet metadata; SDK allocator
 * overhead is separately accounted. The backend and source parents remain
 * borrowed until checked close. All callbacks are required, ABI 1. */
typedef struct {
    uint32_t abi_version,struct_bytes;void *context;
    lie_status (*plan)(void *,size_t raw_bytes,uint32_t cuts,uint64_t cut_bytes,uint64_t *,lie_error *);
    lie_status (*open)(void *,const void *host,size_t bytes,uint32_t cuts,void **packet,lie_error *);
    lie_status (*cut)(void *,void *packet,uint32_t ordinal,size_t offset,size_t bytes,lie_error *);
    lie_status (*record)(void *,void *packet,lie_error *);
    lie_status (*view)(void *,void *packet,uint32_t ordinal,const void **data,size_t *bytes,lie_error *);
    lie_status (*source_done)(void *,void *packet,uint32_t wait,uint32_t *ready,lie_error *);
    /* Return an untaken cut to its original side queue, or a consumed cut only
     * after its explicit consumer loan retired. Safe same-queue reuse can be
     * asynchronous; no host fence is introduced for a dropped tensor. */
    lie_status (*discard)(void *,void *packet,uint32_t ordinal,lie_error *);
    lie_status (*retire)(void *,void **packet,lie_error *);
    uint32_t ordered_consumers; /* view records the original consumer stream. */
    /* Optional transfer of an already-viewed independent cut allocation.
     * Success removes it from packet cleanup without freeing/copying/waiting.
     * The consumer adopts it on the recorded queue and keeps the allocator
     * parent alive until actual retirement. Failure retains the original cut. */
    lie_status (*detach)(void *,void *packet,uint32_t ordinal,lie_error *);
} lie_weight_ahead_backend;
typedef struct {
    uint32_t max_items;
    uint64_t memory_budget_bytes; /* Metadata, eight stacks and admitted runs. */
} lie_weight_ahead_options;
typedef struct {uint64_t metadata_bytes,worker_stack_bytes,total_bytes;} lie_weight_ahead_sizes;
typedef struct {
    uint32_t workers_started,workers_retired,queued_runs,running_runs,ready_runs;
    uint32_t queued_keys,tensor_loans,stopping,failed;
    uint64_t submitted_runs,submitted_keys,taken_keys,dropped_keys,admitted_bytes;
} lie_weight_ahead_state;
/* Original per-run futures: first-shard occurrence, stable physical order,
 * 128 MiB/1 MiB grouping and eight lazy independent workers. Construct/plan
 * read no payload. queue requires unique keys in each input; existing queued
 * keys are ignored. Admission of the complete call precedes reads/uploads.
 * Started reads are never cancelled by drop or another run's failure. */
lie_status lie_weight_ahead_plan(const lie_weight_ahead_options *,lie_weight_ahead_sizes *,lie_error *);
lie_status lie_weight_ahead_create(const lie_weight_ahead_options *,lie_direct_reader *,lie_wake *,
    const lie_weight_ahead_backend *,lie_weight_ahead **,lie_error *);
lie_status lie_weight_ahead_queue(lie_weight_ahead *,const lie_weight_run_item *,uint32_t,lie_error *);
/* poll reports that the named HOST future has returned, not GPU completion.
 * take removes that key and waits only its run, as original Future.result;
 * absent keys return present=0. This blocking operation belongs to cold load,
 * never the serving reactor. A successful take creates an explicit GPU loan. */
lie_status lie_weight_ahead_poll(lie_weight_ahead *,uint64_t key,uint32_t *present,uint32_t *ready,lie_error *);
lie_status lie_weight_ahead_take(lie_weight_ahead *,uint64_t key,lie_weight_tensor **,uint32_t *present,lie_error *);
const void *lie_weight_tensor_data(const lie_weight_tensor *);
size_t lie_weight_tensor_bytes(const lie_weight_tensor *);
/* Release only after the consumer's actual original layer/event retirement.
 * Removing a loan is not a GPU fence and submits no extra compute operation. */
lie_status lie_weight_tensor_release(lie_weight_tensor **,lie_error *);
/* Original record_stream free: all tensor consumers have been submitted on
 * the recorded compute queue. Backend discard retains actual pending readers
 * through its allocator events. Requires ordered_consumers; no host fence. */
lie_status lie_weight_tensor_retire_ordered(lie_weight_tensor **,lie_error *);
typedef struct {void *data;size_t bytes;} lie_weight_detached_tensor;
/* Transfer a viewed cut to a persistent owner, with no GPU operation or HOST
 * fence. Requires optional detach + ordered consumers. Destination is empty
 * and disjoint from the loan/parents. Success clears the loan and excludes the
 * allocation from packet retirement; caller retains its allocator/queue parent.
 * Failure preserves the destination and exact loan. All consumers rebuild the
 * appended backend layout; legacy backends may omit this capability. */
lie_status lie_weight_tensor_detach(lie_weight_tensor **,lie_weight_detached_tensor *,lie_error *);
lie_status lie_weight_ahead_drop(lie_weight_ahead *,const uint64_t *keys,uint32_t,lie_error *);
/* Nonblocking source/unused-result retirement on the creator. Pending work
 * remains admitted and borrowed. Retired loans can free a completed run. */
lie_status lie_weight_ahead_collect(lie_weight_ahead *,lie_error *);
lie_status lie_weight_ahead_snapshot(lie_weight_ahead *,lie_weight_ahead_state *,lie_error *);
/* Immutable creator-only backend capability; no wait or payload access. */
uint32_t lie_weight_ahead_ordered_consumers(const lie_weight_ahead *);
/* Refuses live consumer loans. Cancels only not-started reads, lets running
 * workers return, then drains actual uploads. wait=0 can return INVALID while
 * workers retire; wait=1 implements original cold shutdown's bounded ownership
 * wait. Failed GPU/host release keeps the handle for checked retry. */
lie_status lie_weight_ahead_close(lie_weight_ahead **,uint32_t wait,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
