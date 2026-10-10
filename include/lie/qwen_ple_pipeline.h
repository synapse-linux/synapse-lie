/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_PLE_PIPELINE_H
#define LIE_QWEN_PLE_PIPELINE_H
#include "lie/qwen_model_weights.h"
#include "lie/qwen_modelopt_text_weights.h"
#include "lie/read_ahead.h"
#include "lie/io_pool.h"
#include "lie/table_pages_io.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_qwen_ple_pipeline lie_qwen_ple_pipeline;
typedef enum {LIE_QWEN_PLE_MAPPED=0,LIE_QWEN_PLE_SSD=1} lie_qwen_ple_storage;
typedef struct { uint32_t max_rows,slots,gather_workers;uint64_t host_budget_bytes; } lie_qwen_ple_pipeline_options;
/* Additive storage selection; existing constructors/plans keep mapped RAM.
 * Affine4 SSD uses one shared native 64-worker buffered-read pool and
 * two-entry per-table read-ahead; mapped RAM keeps per-table gather pools and
 * asynchronous current gathers. Explicit 16-worker SSD fallback is supported.
 * Options and existing public structure layouts are unchanged. */
lie_qwen_ple_storage lie_qwen_ple_pipeline_storage(const lie_qwen_ple_pipeline *);
/* Effective selection per table: BF16 stays mapped with no future lookup,
 * even if SSD was requested. The aggregate getter returns SSD iff at least
 * one table uses it. Missing pipeline/ordinal returns MAPPED. The requested
 * SSD option still disables cold page prefetch/lock, including BF16, matching
 * the original engine's separate startup policy. */
lie_qwen_ple_storage lie_qwen_ple_pipeline_table_storage(const lie_qwen_ple_pipeline *,uint32_t ordinal);
/* Borrowed immutable table identity for loader binding; NULL for a missing
 * ordinal. The pipeline and its catalogue must remain alive. */
const lie_qwen_ple_weights *lie_qwen_ple_pipeline_table_binding(const lie_qwen_ple_pipeline *,uint32_t ordinal);
typedef struct {
    uint64_t own_host_bytes,queue_bytes,worker_stack_bytes,total_bytes;
    uint32_t tables,background_workers;
} lie_qwen_ple_pipeline_sizes;
typedef struct {
    const lie_qwen_ple_pipeline *owner;uint32_t ordinal;
    lie_read_ahead_ticket read;
} lie_qwen_ple_pipeline_ticket;
typedef struct {
    uint32_t ready,cancelled;lie_status status;lie_error error;
    const void *data;size_t bytes;lie_affine4_gather_stats stats;
} lie_qwen_ple_pipeline_result;
typedef struct {
    uint32_t borrowers,cached,pending,ready,consumers,retiring,stopping;
    uint64_t submitted,hits,misses,duplicates,evicted,source_bytes,staged_bytes;
} lie_qwen_ple_pipeline_state;
typedef struct {
    uint64_t own_bytes,reader_metadata_bytes,scratch_bytes,worker_stack_bytes,total_bytes,source_bytes;
    uint32_t tables,readers;
} lie_qwen_ple_startup_sizes;
typedef struct {
    uint32_t enabled,sealed,loaded,started,complete,pending,locks_attempted,locked_tables,retained_locks;
    uint64_t source_bytes,live_scratch_bytes;
    lie_status status;lie_error error;
} lie_qwen_ple_startup_state;
lie_status lie_qwen_ple_pipeline_plan_storage(const lie_qwen_model_weights *,const lie_qwen_ple_pipeline_options *,lie_qwen_ple_storage,uint32_t deferred,lie_qwen_ple_pipeline_sizes *,lie_error *);
/* ModelOpt uses the same mapped/SSD row engine and reactive I/O policy. The
 * caller owns every table binding, catalogue, direct queue and wake through
 * checked pipeline close. Tables must follow PLE ordinal and borrow each
 * catalogue n-gram. Existing entry points retain mapped RAM selection. */
lie_status lie_qwen_ple_pipeline_plan_modelopt_storage(const lie_qwen_modelopt_text_weights *,
    const lie_qwen_ple_weights *const *,const lie_qwen_ple_pipeline_options *,
    lie_qwen_ple_storage,lie_qwen_ple_pipeline_sizes *,lie_error *);
lie_status lie_qwen_ple_pipeline_plan_modelopt(const lie_qwen_modelopt_text_weights *,
    const lie_qwen_ple_weights *const *,const lie_qwen_ple_pipeline_options *,
    lie_qwen_ple_pipeline_sizes *,lie_error *);
lie_status lie_qwen_ple_pipeline_create_modelopt_deferred(const lie_qwen_modelopt_text_weights *,
    const lie_qwen_ple_weights *const *,lie_io *,lie_wake *,
    const lie_qwen_ple_pipeline_options *,lie_qwen_ple_pipeline **,lie_error *);
lie_status lie_qwen_ple_pipeline_create_modelopt_deferred_storage(const lie_qwen_modelopt_text_weights *,
    const lie_qwen_ple_weights *const *,lie_io *,lie_wake *,
    const lie_qwen_ple_pipeline_options *,lie_qwen_ple_storage,
    lie_qwen_ple_pipeline **,lie_error *);
lie_status lie_qwen_ple_pipeline_pin_modelopt(lie_qwen_ple_pipeline *,
    const lie_qwen_modelopt_text_weights *,lie_io *,uint32_t max_rows,lie_error *);
lie_status lie_qwen_ple_pipeline_create_storage(const lie_qwen_model_weights *,lie_io *,lie_wake *,const lie_qwen_ple_pipeline_options *,lie_qwen_ple_storage,uint32_t deferred,lie_qwen_ple_pipeline **,lie_error *);
lie_status lie_qwen_ple_pipeline_startup_plan_storage(const lie_qwen_model_weights *,lie_qwen_ple_storage,lie_qwen_ple_startup_sizes *,lie_error *);
lie_status lie_qwen_ple_pipeline_startup_plan_modelopt(const lie_qwen_modelopt_text_weights *,
    const lie_qwen_ple_weights *const *,lie_qwen_ple_startup_sizes *,lie_error *);
lie_status lie_qwen_ple_pipeline_startup_plan_modelopt_storage(const lie_qwen_modelopt_text_weights *,
    const lie_qwen_ple_weights *const *,lie_qwen_ple_storage,
    lie_qwen_ple_startup_sizes *,lie_error *);
lie_status lie_qwen_ple_pipeline_startup_bind_modelopt(lie_qwen_ple_pipeline *,
    const lie_qwen_modelopt_text_weights *,lie_error *);
/* Original complete-table cold startup, separate from sparse row futures.
 * Plan admits all simultaneously live temporary readers/buffers/stacks before
 * GPU/weight loading. Enable creates metadata only. Each table starts at its
 * original attached PLE weight-loading point, through its existing future
 * queue and shared wake; no per-request or extra inference worker is created.
 * Seal on BOTH loading success and failure; poll drains all started reads
 * before reporting readiness. Started reads are never cancelled on failure. */
lie_status lie_qwen_ple_pipeline_startup_plan(const lie_qwen_model_weights *,lie_qwen_ple_startup_sizes *,lie_error *);
lie_status lie_qwen_ple_pipeline_startup_enable(lie_qwen_ple_pipeline *,uint64_t budget,lie_error *);
lie_status lie_qwen_ple_pipeline_startup_bind(lie_qwen_ple_pipeline *,const lie_qwen_model_weights *,lie_error *);
/* Same exclusive bind, additionally requiring deferred original map timing. */
lie_status lie_qwen_ple_pipeline_startup_bind_deferred(lie_qwen_ple_pipeline *,const lie_qwen_model_weights *,lie_error *);
/* Open the next table's mappings without starting reads, so the original
 * optional weight_scale GPU -> HOST read occurs before table prefetch. The
 * split keeps mappings owned on failure; startup_start also maps when needed
 * for legacy callers that do not have an intervening scalar-loading step. */
lie_status lie_qwen_ple_pipeline_startup_map(lie_qwen_ple_pipeline *,uint32_t ordinal,lie_error *);
lie_status lie_qwen_ple_pipeline_startup_start(lie_qwen_ple_pipeline *,uint32_t ordinal,lie_error *);
lie_status lie_qwen_ple_pipeline_startup_seal(lie_qwen_ple_pipeline *,uint32_t loaded,lie_error *);
lie_status lie_qwen_ple_pipeline_startup_poll(lie_qwen_ple_pipeline *,uint32_t *ready,lie_error *);
lie_status lie_qwen_ple_pipeline_startup_ready(lie_qwen_ple_pipeline *,lie_error *);
/* Called by the shared engine AFTER complete State and BEFORE Graphs.warm.
 * Original eligibility is budget-total_estimate >= every unique table's
 * component bytes. Lock refusal is best effort; failed unlock retains its
 * exact still-held interval/mappings through checked pipeline close. */
lie_status lie_qwen_ple_pipeline_startup_lock(lie_qwen_ple_pipeline *,uint64_t budget,uint64_t total_estimate,lie_error *);
lie_status lie_qwen_ple_pipeline_startup_snapshot(lie_qwen_ple_pipeline *,lie_qwen_ple_startup_state *,lie_error *);
/* Model-wide sparse table futures, never per HTTP request. Metadata-only plan;
 * no payload/hash, GPU or worker. Includes raw result/scratch/key pools, one
 * one-worker future queue per PLE table, one shared lazy gather pool for all
 * SSD tables, and per-table gather pools for mapped tables, including admitted
 * helper stacks (the dispatch caller is already a future-queue worker).
 * queue_bytes describes future queues; own_host_bytes
 * includes gather-pool metadata. background_workers counts future plus unique
 * maximum lazy gather helpers, excluding the direct queue.
 * Excludes borrowed model/index, direct queue, shared wake and OS overhead. */
lie_status lie_qwen_ple_pipeline_plan(const lie_qwen_model_weights *,const lie_qwen_ple_pipeline_options *,lie_qwen_ple_pipeline_sizes *,lie_error *);
/* Matching admission for create_deferred: includes three distinct component
 * mapping owners per shard, in addition to the whole-file gather owners. */
lie_status lie_qwen_ple_pipeline_plan_deferred(const lie_qwen_model_weights *,const lie_qwen_ple_pipeline_options *,lie_qwen_ple_pipeline_sizes *,lie_error *);
/* Every queue in the inference group, including direct, must notify wake.
 * Model/index/direct/wake outlive checked pipeline close. Partial failure may
 * retain a handle with live producers; close preserves it until they retire. */
lie_status lie_qwen_ple_pipeline_create(const lie_qwen_model_weights *,lie_io *direct,lie_wake *,const lie_qwen_ple_pipeline_options *,lie_qwen_ple_pipeline **,lie_error *);
/* Native cold loader: admits buffers/queues and mapping metadata but creates
 * no table mmap here. startup_enable admits page-reader metadata; startup_map
 * first requires that table's actual GPU constant check, then creates its
 * original separate component/whole-file mappings in shard order. After the
 * optional scale is loaded, startup_start submits its page reads. Started reads and partial
 * mapping failures retain their owners for checked close. Serving requires the
 * sealed, successful startup retirement. Legacy create keeps eager mappings. */
lie_status lie_qwen_ple_pipeline_create_deferred(const lie_qwen_model_weights *,lie_io *direct,lie_wake *,
    const lie_qwen_ple_pipeline_options *,lie_qwen_ple_pipeline **,lie_error *);
lie_status lie_qwen_ple_pipeline_pin(lie_qwen_ple_pipeline *,const lie_qwen_model_weights *,lie_io *,uint32_t max_rows,lie_error *);
lie_status lie_qwen_ple_pipeline_unpin(lie_qwen_ple_pipeline *,lie_error *);
lie_wake *lie_qwen_ple_pipeline_wake(const lie_qwen_ple_pipeline *);
/* Conservative whole-window preflight: room for one current read/table plus
 * one optional next-piece read. accepted0 changes no inference state/loan.
 * Detached completed work may be collected. Creator serialization keeps this
 * admission stable until the immediately following window submissions. */
lie_status lie_qwen_ple_pipeline_admit(lie_qwen_ple_pipeline *,uint32_t next_piece,uint32_t *accepted,lie_error *);
lie_status lie_qwen_ple_pipeline_prefetch(lie_qwen_ple_pipeline *,uint32_t ordinal,const uint64_t *,uint32_t count,uint32_t *accepted,lie_error *);
lie_status lie_qwen_ple_pipeline_gather(lie_qwen_ple_pipeline *,uint32_t ordinal,const uint64_t *,uint32_t count,lie_qwen_ple_pipeline_ticket *,uint32_t *accepted,lie_error *);
lie_status lie_qwen_ple_pipeline_observe(lie_qwen_ple_pipeline *,lie_qwen_ple_pipeline_ticket,lie_qwen_ple_pipeline_result *,lie_error *);
lie_status lie_qwen_ple_pipeline_release(lie_qwen_ple_pipeline *,lie_qwen_ple_pipeline_ticket,lie_error *);
lie_status lie_qwen_ple_pipeline_cancel(lie_qwen_ple_pipeline *,lie_qwen_ple_pipeline_ticket,lie_error *);
lie_status lie_qwen_ple_pipeline_snapshot(lie_qwen_ple_pipeline *,lie_qwen_ple_pipeline_state *,lie_error *);
lie_status lie_qwen_ple_pipeline_gather_snapshot(lie_qwen_ple_pipeline *,uint32_t ordinal,lie_io_pool_state *,lie_error *);
/* Whole-file mapping address-space bytes, including separate table mappings
 * of the same file. Distinct from resident RAM and owned heap accounting. */
lie_status lie_qwen_ple_pipeline_mapping_snapshot(lie_qwen_ple_pipeline *,uint64_t *,lie_error *);
/* Refuses borrowers before mutation. Then removes future eligibility, cancels
 * and retires only owned reads/queues. Returns INVALID while actual I/O runs;
 * caller waits on shared wake, drains it, and retries. Never closes direct,
 * wake, model/index or an external buffer. No blocking read/join of live work. */
lie_status lie_qwen_ple_pipeline_close(lie_qwen_ple_pipeline **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
