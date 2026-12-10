/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GDN_CYCLE_H
#define LIE_CUDA_GDN_CYCLE_H
#include "lie/cuda_gdn_pending.h"
#include "lie/cuda_gdn_round.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_GDN_CYCLE_ABI 1u
typedef struct lie_cuda_gdn_cycle lie_cuda_gdn_cycle;
typedef struct {
    uint64_t device_bytes,pinned_bytes,metadata_bytes;
} lie_cuda_gdn_cycle_sizes;
typedef enum {
    LIE_GDN_CYCLE_Q,LIE_GDN_CYCLE_K,LIE_GDN_CYCLE_V,LIE_GDN_CYCLE_G,
    LIE_GDN_CYCLE_BETA,LIE_GDN_CYCLE_PROJECTION,LIE_GDN_CYCLE_Y,
    LIE_GDN_CYCLE_OUT,LIE_GDN_CYCLE_XS,LIE_GDN_CYCLE_INTEGERS,
    LIE_GDN_CYCLE_POINTERS,LIE_GDN_CYCLE_COMMIT_COUNTS,LIE_GDN_CYCLE_FIELD_COUNT
} lie_cuda_gdn_cycle_field;
typedef struct { lie_cuda_span buffers[LIE_GDN_CYCLE_FIELD_COUNT]; } lie_cuda_gdn_cycle_fields;
typedef struct {
    uint64_t bytes[LIE_GDN_CYCLE_FIELD_COUNT];
    uint64_t device_bytes,pinned_bytes,metadata_bytes;
} lie_cuda_gdn_cycle_fields_sizes;
#define LIE_CUDA_GDN_Y_FACTORY_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes;
    void *context;
    lie_status (*acquire)(void *,uint64_t bytes,lie_cuda_span *,lie_error *);
    lie_status (*retire)(void *,lie_cuda_span,lie_error *);
} lie_cuda_gdn_y_factory;
#define LIE_CUDA_GDN_TABLE_FACTORY_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes;
    void *context;
    /* INTEGERS/POINTERS/COMMIT_COUNTS only. Logical HOST/DEVICE extents must
     * equal bytes; HOST is pinned, writable, retained until actual completion.
     * Partial acquisition loans must be retired by the provider after drain. */
    lie_status (*acquire)(void *,lie_cuda_gdn_cycle_field,uint64_t bytes,lie_cuda_span *host,lie_cuda_span *device,lie_error *);
    lie_status (*retire_host)(void *,lie_cuda_gdn_cycle_field,lie_cuda_span,lie_error *);
    lie_status (*retire_device)(void *,lie_cuda_gdn_cycle_field,lie_cuda_span,lie_error *);
} lie_cuda_gdn_table_factory;
typedef struct { lie_cuda_span conv_w,a_log,dt_bias,norm_w;float epsilon;uint32_t convention; } lie_cuda_gdn_cycle_weights;
typedef struct {
    lie_cuda_span counts; /* Immutable HOST I32[streams]. */
    lie_cuda_span projection,convolution,starts;
    /* DEVICE P[layers,max_rows,pw], CONV I64[layers,streams], STARTS I32[N+1]. */
    uint32_t streams,layers,rows,max_rows,nk,nv;
} lie_cuda_gdn_cycle_commit;
/* Pure C17 planning for original [2,layers,max_rows] K/V/G/B banks,
 * retained per-layer projection P, shared Q/Y/OUT/XS and sealed tables.
 * Core/binding allocations and cycle metadata are counted in metadata_bytes.
 * The external caller owns/admitted device arena and borrowed nondefault
 * stream. No numerical allocation, CUDA call or context-quality claim here. */
lie_status lie_cuda_gdn_cycle_plan(const lie_pending_rows_options *,uint32_t nk,uint32_t nv,
                                  lie_cuda_gdn_cycle_sizes *,lie_error *);
/* Pure planning for separate DEVICE loans. device_bytes sums logical extents
 * without arena padding. The caller separately admits complete backing spans.
 * Q/K/XS align16, G/BETA/INTEGERS/COMMIT_COUNTS align4, POINTERS align8,
 * V/PROJECTION/Y/OUT align2. No CUDA allocation or numerical execution. */
lie_status lie_cuda_gdn_cycle_fields_plan(const lie_pending_rows_options *,uint32_t nk,uint32_t nv,
                                         lie_cuda_gdn_cycle_fields_sizes *,lie_error *);
/* Same logical bounds, but private pinned staging is only counts/status.
 * Exact round HOST/DEVICE tables come from the supplied original factories. */
lie_status lie_cuda_gdn_cycle_factories_plan(const lie_pending_rows_options *,uint32_t nk,uint32_t nv,
                                            lie_cuda_gdn_cycle_fields_sizes *,lie_error *);
/* Creator-thread/current-device only. Pins core/binding metadata, allocates
 * private pinned table/control staging and one completion event. The arena
 * is borrowed, aligned256 and retained until close; model/state/scratch owners
 * must pin their actual allocations/stream through all submitted consumers.
 * No compute stream/worker is created, no numerical state is initialized.
 * On partial CUDA creation failure, nonnull poisoned handle must be closed.
 * All budgets/host-loan geometry are refused before first CUDA access. */
lie_status lie_cuda_gdn_cycle_create(lie_pending_rows *,uint32_t nk,uint32_t nv,
                                    lie_cuda_span arena,void *stream,uint64_t metadata_budget,
                                    uint64_t pinned_budget,lie_cuda_gdn_cycle **,lie_error *);
/* Additive constructor: borrows separate original Scratch and model-window
 * tensors, including all projection planes and shared OUT/XS. Copies the HOST
 * descriptor, retains every complete DEVICE span through close, and rejects
 * any overlap between them, core, descriptor or destination before CUDA.
 * Allocates only the same pinned metadata/event as the arena constructor.
 * Y is an external max_rows loan here; this API does not implement the original
 * per-tree at::empty factory or select the collective model graph. */
lie_status lie_cuda_gdn_cycle_create_fields(lie_pending_rows *,uint32_t nk,uint32_t nv,
                                           const lie_cuda_gdn_cycle_fields *,void *stream,
                                           uint64_t metadata_budget,uint64_t pinned_budget,
                                           lie_cuda_gdn_cycle **,lie_error *);
/* Original Y lifetime: Y field must be empty; every other full loan is retained.
 * Copies factory operations. After front, acquire requests exact rows*nv*128*2
 * bytes, then complete validation precedes tree/back. Successful back returns
 * Y to the same ordered allocator via retire, without a HOST wait. Operations
 * must not reenter the cycle; context/allocator/queue remain pinned to close.
 * Acquire failure with a nonempty loan, partial numerical failure, invalid Y
 * or retire failure poisons and retains Y through successful failure drain.
 * The provider owns checked retirement even for its invalid partial loan. */
lie_status lie_cuda_gdn_cycle_create_factory(lie_pending_rows *,uint32_t nk,uint32_t nv,
                                            const lie_cuda_gdn_cycle_fields *,const lie_cuda_gdn_y_factory *,
                                            void *stream,uint64_t metadata_budget,uint64_t pinned_budget,
                                            lie_cuda_gdn_cycle **,lie_error *);
/* All Y/INTEGERS/POINTERS/COMMIT_COUNTS fields must be absent. Copies both
 * factories; exact round I32 then I64 pinned/nonblocking uploads occur at begin.
 * Pinned sources retire on the first completed frontier. DEVICE tables remain
 * through acceptance/discard; exact accepted counts acquire only at commit.
 * No extra compute stream, worker, copy event or unconditional HOST wait. */
lie_status lie_cuda_gdn_cycle_create_factories(lie_pending_rows *,uint32_t nk,uint32_t nv,
    const lie_cuda_gdn_cycle_fields *,const lie_cuda_gdn_y_factory *,const lie_cuda_gdn_table_factory *,
    void *stream,uint64_t metadata_budget,uint64_t pinned_budget,lie_cuda_gdn_cycle **,lie_error *);
/* Core must have begun the cohort. Bind retained original tables from stable
 * states and stage I32/I64 asynchronously on the borrowed stream. Device state
 * loans are disjoint from the whole cycle arena or complete separate fields.
 * No numerical enqueue yet.
 * Tables, both scratch banks and selected state loans stay pinned until the
 * whole model/cycle and acceptance frontier has completed or drained. */
lie_status lie_cuda_gdn_cycle_begin(lie_cuda_gdn_cycle *,lie_pending_rows_ticket,lie_cuda_span states,lie_error *);
/* One-token decode per stream using caller-owned alternate banks. The two
 * immutable HOST span arrays are layer-major [layers,streams]. The accepted
 * recurrence and convolution are materialized in those banks and leave no
 * scratch rows for a later cohort to replay. It requires the retained table
 * arena and a frontier without pending replay. */
lie_status lie_cuda_gdn_cycle_begin_paired(lie_cuda_gdn_cycle *,lie_pending_rows_ticket,
    lie_cuda_span states,lie_cuda_span destination_convolution,lie_cuda_span destination_recurrent,lie_error *);
/* Borrow exact owned-buffer front/tree/back descriptor for the next layer.
 * Caller produces P with the actual GPU input projection before enqueue and
 * consumes OUT/XS before the next layer overwrites shared intermediates.
 * Weights stay borrowed/immutable. Selected recurrent pointers are independent
 * of scratch parity. No CPU model arithmetic or numerical state publication. */
/* Read-only geometry preflight for any layer of the active ticket, including
 * submitted prefix layers. Does not acquire submission order or advance state.
 * Enqueue and the ordinary layer loan still require the next unsubmitted layer. */
lie_status lie_cuda_gdn_cycle_layer_inspect(lie_cuda_gdn_cycle *,lie_pending_rows_ticket,uint32_t,
    const lie_cuda_gdn_cycle_weights *,lie_cuda_gdn_round_args *,lie_error *);
lie_status lie_cuda_gdn_cycle_layer(lie_cuda_gdn_cycle *,lie_pending_rows_ticket,uint32_t,
                                   const lie_cuda_gdn_cycle_weights *,lie_cuda_gdn_round_args *,lie_error *);
/* Metadata preflight for an enclosing model's complete independent operands.
 * Rejects aliases with the whole cycle arena/fields, either scratch bank,
 * current/retained states and HOST table/core metadata, beyond one layer's
 * active slices. No allocation, numerical enqueue or layer attempt. */
lie_status lie_cuda_gdn_cycle_outer_validate(lie_cuda_gdn_cycle *,lie_pending_rows_ticket,
    const lie_cuda_span *,uint32_t count,lie_error *);
/* Full primitive/guard and canonical owned-buffer binding validated before
 * core layer attempt and first numerical enqueue. guard is zero-span or an
 * immutable device U32; lies outside the whole arena. Success is submission,
 * partial failure poisons/retains all loans and cancels future layer attempts. */
lie_status lie_cuda_gdn_cycle_enqueue(lie_cuda_gdn_cycle *,lie_pending_rows_ticket,uint32_t,
                                     const lie_cuda_gdn_round_args *,lie_cuda_span guard,lie_error *);
/* Stop future submission, after all outer model producers/consumers have been
 * queued on this stream. Copy final propagated model validation status and
 * record event. EXECUTED requires every layer and nonempty final status.
 * SUPPRESSED requires no attempts or one immutable nonzero whole-cycle guard
 * shared by all submitted numerical stages, identical to status. The caller
 * proves suppression of any outer model producers too. UNCERTAIN explicitly
 * seals an abort. No automatic recovery or rollback after in-place folds. */
lie_status lie_cuda_gdn_cycle_seal(lie_cuda_gdn_cycle *,lie_pending_rows_ticket,
                                  lie_cuda_span status,uint32_t outcome,lie_error *);
/* Nonblocking event query; completes the shared-core numerical frontier only
 * on actual cudaSuccess. A nonzero final validation/failed suppression proof
 * poisons. CUDA error keeps resources pinned for a successful failure drain. */
lie_status lie_cuda_gdn_cycle_poll(lie_cuda_gdn_cycle *,lie_pending_rows_ticket,uint32_t *done,lie_error *);
/* Completed candidate only. Copy/freeze validated counts and admit irrevocable
 * acceptance in the core. Caller then queues actual convolution/PLE/KV/history
 * commit producers/consumers, including the retained P operands, on this stream.
 * HOST counts returned are immutable through accept_poll; no per-round alloc.
 * Convolution may use accept_convolution below; the caller still queues all
 * remaining model-specific PLE/KV/history commit producers and consumers. */
lie_status lie_cuda_gdn_cycle_accept_begin(lie_cuda_gdn_cycle *,lie_pending_rows_ticket,
                                          const int32_t *,uint32_t,lie_cuda_gdn_cycle_commit *,lie_error *);
/* ACCEPTING/COMMITTING only, once per admitted commit. Seal frozen counts into
 * a separate bounded DEVICE count slice and submit the qualified original
 * convolution window shift on the borrowed stream. P, selected convolution
 * loans and STARTS remain retained. No allocation, bank publication, implicit
 * wait, guard-dependent partial acceptance or extra worker. Full validation
 * precedes first upload; a partial upload/enqueue failure poisons and retains
 * every loan for actual drain. Caller then queues PLE/KV/history consumers and
 * seals/polls the second event. Duplicate submission refuses; no automatic
 * replay or rollback follows a partially submitted commit. */
lie_status lie_cuda_gdn_cycle_accept_convolution(lie_cuda_gdn_cycle *,lie_pending_rows_ticket,lie_error *);
/* After actual acceptance commits have been queued, record a second frontier
 * using the same retired event. Nonempty propagated commit status is required.
 * Commit admission cannot be cancelled/discarded; uncertain failure poisons. */
lie_status lie_cuda_gdn_cycle_accept_seal(lie_cuda_gdn_cycle *,lie_pending_rows_ticket,lie_cuda_span,lie_error *);
lie_status lie_cuda_gdn_cycle_accept_poll(lie_cuda_gdn_cycle *,lie_pending_rows_ticket,uint32_t *done,lie_error *);
/* Whether the current round publishes materialized alternate banks. */
int lie_cuda_gdn_cycle_paired(const lie_cuda_gdn_cycle *);
/* READY numerical round only; consumes completed preceding folds or preserves
 * suppressed preceding rows, according to the core outcome. No bank flip. */
lie_status lie_cuda_gdn_cycle_discard(lie_cuda_gdn_cycle *,lie_pending_rows_ticket,lie_error *);
/* An enclosing model can fail after a successful GDN stage or during its
 * irrevocable acceptance. Stop further submissions and retain all loans for
 * the existing checked failure drain/close. Never publishes or rolls back.
 * Also covers core-begun/cycle-begin failure. Creator and generation checked. */
lie_status lie_cuda_gdn_cycle_abort(lie_cuda_gdn_cycle *,lie_pending_rows_ticket,lie_error *);
/* Idle or poisoned only. Failure path drains the borrowed stream before
 * poisoning core/retiring every loan. Failed drain/free/event destroy retains
 * handle and resources. Does not free the arena/fields, states or borrowed stream. */
lie_status lie_cuda_gdn_cycle_close(lie_cuda_gdn_cycle **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
