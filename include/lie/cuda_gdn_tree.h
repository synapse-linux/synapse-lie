/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GDN_TREE_H
#define LIE_CUDA_GDN_TREE_H
#include "lie/cuda_qmm.h"
#include "lie/gdn_convention.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_GDN_TREE_ABI 1u
typedef enum { LIE_GDN_TREE_BF16=0, LIE_GDN_TREE_F32=1 } lie_cuda_gdn_tree_key_type;
typedef struct {
    uint32_t abi_version, struct_bytes;
    int32_t device;
    uint32_t grid_x, grid_y, grid_z, shared_bytes;
} lie_cuda_gdn_tree_launch;
typedef enum {
    LIE_GDN_TREE_Q, LIE_GDN_TREE_K, LIE_GDN_TREE_V,
    LIE_GDN_TREE_G, LIE_GDN_TREE_BETA,
    LIE_GDN_TREE_STATE, LIE_GDN_TREE_TABLE, LIE_GDN_TREE_STARTS,
    LIE_GDN_TREE_PLAN, LIE_GDN_TREE_Y,
    LIE_GDN_TREE_PENDING_K, LIE_GDN_TREE_PENDING_V,
    LIE_GDN_TREE_PENDING_G, LIE_GDN_TREE_PENDING_BETA,
    LIE_GDN_TREE_PENDING_ROWS, LIE_GDN_TREE_PENDING_COUNTS,
    LIE_GDN_TREE_FINAL_STATE, LIE_GDN_TREE_FINAL_TABLE,
    LIE_GDN_TREE_BUFFER_COUNT
} lie_cuda_gdn_tree_buffer;
typedef struct {
    uint32_t abi_version, struct_bytes;
    uint32_t nodes, streams, max_rows, slots, hk, hv, dv, key_type;
    uint32_t table_mode, save_final;
    uint32_t pending_nodes, pending_width, pending_row_stride, pending_count_stride;
    lie_cuda_gdn_tree_launch launch;
    void *stream;
    lie_cuda_span buffers[LIE_GDN_TREE_BUFFER_COUNT];
    /* Immutable HOST arrays of lie_cuda_span[streams], describing every
     * pointed-to F32[hv,dv,128] state in device TABLE/FINAL_TABLE order.
     * Zero in single-state mode; final_loans also zero without save_final. */
    lie_cuda_span state_loans, final_loans;
    uint32_t convention; /* lie_gdn_convention; immutable with weights/state. */
} lie_cuda_gdn_tree_args;
typedef struct {
    uint32_t value_rows, warps, slot_capacity, threads;
    uint32_t grid_x, grid_y, grid_z, shared_bytes;
    uint64_t state_bytes;
    uint64_t bytes[LIE_GDN_TREE_BUFFER_COUNT];
} lie_cuda_gdn_tree_sizes;
typedef struct {
    lie_cuda_span k, v, g, beta;
} lie_cuda_gdn_replay_layer;
typedef enum {
    LIE_GDN_REPLAY_TABLE, LIE_GDN_REPLAY_ROWS, LIE_GDN_REPLAY_COUNTS,
    LIE_GDN_REPLAY_OUT, LIE_GDN_REPLAY_BUFFER_COUNT
} lie_cuda_gdn_replay_buffer;
typedef struct {
    uint32_t abi_version, struct_bytes;
    uint32_t layers, streams, hk, hv, dv, key_type;
    uint32_t saved_nodes, width, row_stride, count_stride, in_place;
    lie_cuda_gdn_tree_launch launch;
    void *stream;
    lie_cuda_span buffers[LIE_GDN_REPLAY_BUFFER_COUNT];
    /* Immutable HOST metadata: replay_layer[layers], then span[streams*layers]
     * in stream-major/layer-minor order. Device TABLE contains K/V/G/B for
     * each layer, followed by those state addresses, exactly as upstream. */
    lie_cuda_span layer_loans, state_loans;
    uint32_t convention; /* lie_gdn_convention; immutable with weights/state. */
} lie_cuda_gdn_replay_args;
typedef struct {
    uint32_t threads, grid_x, grid_y, grid_z;
    uint64_t state_bytes, k_bytes, v_bytes, gate_bytes;
    uint64_t bytes[LIE_GDN_REPLAY_BUFFER_COUNT];
} lie_cuda_gdn_replay_sizes;
/* Owner preparation outside capture; no process-global cache. */
lie_status lie_cuda_gdn_tree_prepare(lie_cuda_gdn_tree_launch *, lie_error *);
/* Pure C17 metadata/loan validation. No CUDA access or model arithmetic.
 * Required span prefixes are checked; unused spans must be exactly zero.
 * Outputs and error storage must be independent of all borrowed inputs.
 * Size metadata remains untouched on every refusal. */
lie_status lie_cuda_gdn_tree_layout(const lie_cuda_gdn_tree_args *, lie_cuda_gdn_tree_sizes *, lie_error *);
lie_status lie_cuda_gdn_tree_validate(const lie_cuda_gdn_tree_args *, lie_cuda_gdn_tree_sizes *, lie_error *);
lie_status lie_cuda_gdn_tree_guard_validate(const lie_cuda_gdn_tree_args *, lie_cuda_span, lie_error *);
lie_status lie_cuda_gdn_replay_layout(const lie_cuda_gdn_replay_args *, lie_cuda_gdn_replay_sizes *, lie_error *);
lie_status lie_cuda_gdn_replay_validate(const lie_cuda_gdn_replay_args *, lie_cuda_gdn_replay_sizes *, lie_error *);
lie_status lie_cuda_gdn_replay_guard_validate(const lie_cuda_gdn_replay_args *, lie_cuda_span, lie_error *);
/* The owner seals device tables from validated host metadata before enqueue.
 * This low-level validator checks declared loans, not device table contents:
 * starts run from0 to nodes, each range <=max_rows; PLAN is the original
 * (node,source,dest) schedule; slot0 chains visit rows in order. Pointer tables
 * match the HOST loan arrays. Counts are nonnegative and <=width; held row
 * indices are in [0,pending_nodes) or [0,saved_nodes). Strided row/count
 * padding is never a logical row. Every table/descriptor remains immutable
 * through completion; publication/sealing belongs to the C inference owner.
 * Readonly row/count slices may share/broadcast storage with zero stride.
 * Signed-int stream*stride intermediates must remain representable.
 *
 * Pending tree rows update each committed input state IN PLACE before current
 * window computation. Current tree states remain pending unless save_final
 * explicitly requests a chain final state. A final may exactly alias its own
 * input state; partial/cross-stream alias and overlapping mutable states are
 * refused. Pure readonly operands may overlap. Replay copies to OUT or updates
 * all table states in place; OUT must be disjoint from every input.
 *
 * No allocation, extra thread, host wait, HTTP dependency or CPU forward.
 * Success is submission only. Even on partial failure, retain all device and
 * host loans/stream until an explicit event completion or failed-owner drain.
 * Retiring a current window must not discard earlier accepted pending rows. */
lie_status lie_cuda_gdn_tree_enqueue(const lie_cuda_gdn_tree_args *, lie_error *);
lie_status lie_cuda_gdn_tree_guard_enqueue(const lie_cuda_gdn_tree_args *, lie_cuda_span, lie_error *);
lie_status lie_cuda_gdn_replay_enqueue(const lie_cuda_gdn_replay_args *, lie_error *);
lie_status lie_cuda_gdn_replay_guard_enqueue(const lie_cuda_gdn_replay_args *, lie_cuda_span, lie_error *);
/* Guard is immutable aligned device U32[1], disjoint from every used device
 * span and HOST metadata array. Nonzero suppresses every operand read/write,
 * including pointer-table reads and in-place pending/replay updates. Never
 * resets/overwrites guard. Zero retains original numerical operation order. */
#ifdef __cplusplus
}
#endif
#endif
