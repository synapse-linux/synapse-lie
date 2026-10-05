/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GDN_PENDING_H
#define LIE_CUDA_GDN_PENDING_H
#include "lie/pending_rows.h"
#include "lie/cuda_gdn_tables.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_GDN_PENDING_ABI 1u
typedef struct lie_cuda_gdn_pending lie_cuda_gdn_pending;
typedef struct {
    uint64_t id;
    /* HOST span[layers], selected per-layer committed state independent of
     * the current scratch parity. Caller retains actual device allocations. */
    lie_cuda_span convolution, recurrent;
} lie_cuda_gdn_pending_state;
typedef struct {
    const lie_cuda_gdn_tables_args *args;
    lie_cuda_gdn_tables_info info;
    lie_cuda_span integers, pointers;
    /* Immutable HOST span[layers,streams], convenient for actual round loan
     * arrays. These contain the same selected addresses as device tables. */
    lie_cuda_span convolution, recurrent;
} lie_cuda_gdn_pending_view;
/* C17 numerical-boundary metadata owner, not a model executor. Fixed bounded
 * HOST allocation at create, no per-round allocation, CUDA call, extra thread,
 * host wait or model arithmetic. Pins the generic shared-core owner until
 * close. The owner thread is inherited from that core owner.
 * NK8/NV24 or NK16/NV48. Budgets include worst-case zero-padded HELD tables.
 * Pure planning excludes device scratch/table/model allocations. */
lie_status lie_cuda_gdn_pending_plan(const lie_pending_rows_options *, uint32_t nk,
                                    uint32_t nv, size_t *, lie_error *);
lie_status lie_cuda_gdn_pending_create(lie_pending_rows *, uint32_t nk, uint32_t nv,
                                      size_t budget, lie_cuda_gdn_pending **, lie_error *);
/* ACTIVE, before any layer attempted, once per generation. State descriptors
 * are bound by stable ID, may arrive in any order, and are copied into retained
 * immutable HOST loans. Prior accepted prefixes come from the core owner.
 * Produces exact original Tables bytes for caller-owned upload/sealing. All
 * refusal outputs and core state remain unchanged. No acceptance/bank flip.
 * Inputs/outputs/errors are independent of owned storage; device addresses
 * must identify their actual retained allocations and selected state banks.
 * View loans last through completion and acceptance/discard, then become
 * invalid. A later bind can reuse storage only after that frontier retires.
 * Caller must retain uploaded tables, states and both scratch banks through
 * actual completion/drain. This owner does not observe device events, seal
 * device tables or prove numerical completion on the caller's behalf. */
lie_status lie_cuda_gdn_pending_bind(lie_cuda_gdn_pending *, lie_pending_rows_ticket,
                                    lie_cuda_span states, lie_cuda_gdn_pending_view *, lie_error *);
/* Refuses while a bound round is ACTIVE/SEALED/READY. FAILED may close only
 * after caller-proved numerical drain, as required by shared-core complete.
 * No implicit cancellation, device drain or model-state abandonment. */
lie_status lie_cuda_gdn_pending_close(lie_cuda_gdn_pending **, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
