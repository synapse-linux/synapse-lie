/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GDN_TABLES_H
#define LIE_CUDA_GDN_TABLES_H
#include "lie/cuda_gdn_tree.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_GDN_TABLES_ABI 1u
typedef struct {
    uint32_t rows, pending_count;
    /* HOST I32[pending_count], indexing the preceding scratch bank, followed
     * by HOST span[layers] describing conv and selected committed RS loans. */
    lie_cuda_span pending_rows, conv_loans, state_loans;
} lie_cuda_gdn_segment;
typedef struct {
    uint32_t abi_version, struct_bytes, streams, layers, nk, nv;
    uint32_t saved_nodes, current_parity;
    lie_cuda_span segments; /* Immutable HOST segment[streams]. */
} lie_cuda_gdn_tables_args;
typedef struct {
    uint32_t rows, streams, layers, width, max_rows, slots, folds, current_parity;
    uint64_t i32_bytes, i64_bytes, conv_bytes, state_bytes;
    /* Element offsets, not bytes. I32: SID, WIN, PLAN, STARTS, HELD, COUNTS.
     * I64: CONV[layer,stream], STATE[layer,stream]. */
    uint64_t sid, windows, plan, starts, held, counts, conv, state;
} lie_cuda_gdn_tables_info;
/* Exact original gdn_multi.Tables host packing for nonempty contiguous chains.
 * All pending rows index [0,saved_nodes) in the PRECEDING scratch bank;
 * duplicates/order are retained. Width is max(pending_count,1), padding zero.
 * Device pointers fit signed I64 and describe the selected per-layer RS bank.
 * These functions read real HOST descriptors and integers, never device data.
 * No allocation, model arithmetic, CUDA call, thread, HTTP or host wait.
 * Caller serializes immutable inputs. Every refusal leaves outputs/info intact.
 * Layout/pack info, mutable used prefixes and all borrowed inputs are disjoint;
 * error storage is independent caller-owned memory. Unused suffixes stay intact.
 * Pack only builds host tables. Upload/sealing, scratch bank/layer binding,
 * GPU completion, failure drain and accepted pending ownership remain with the
 * inference owner; pointer contents must match these retained host loans. */
lie_status lie_cuda_gdn_tables_layout(const lie_cuda_gdn_tables_args *, lie_cuda_gdn_tables_info *, lie_error *);
lie_status lie_cuda_gdn_tables_pack(const lie_cuda_gdn_tables_args *, lie_cuda_span, lie_cuda_span,
                                  lie_cuda_gdn_tables_info *, lie_error *);
typedef struct {
    uint32_t width, next_parity;
    uint64_t rows_bytes, counts_bytes;
} lie_cuda_gdn_keep_info;
/* Original keep prefix metadata; kept is immutable HOST I32[streams].
 * Returns HELD[streams,width] (zero padding), COUNTS[streams] and 1-cur.
 * Never mutates the scratch owner. The owner publishes only after successful
 * completion and acceptance of the whole round, retaining preceding accepted
 * pending rows until their folds complete. A failed in-place fold is not a
 * rollback; poison/drain the affected owner rather than replay uncertain state.
 * No bank flip is performed by layout, pack, refusal or a cancelled submission.
 * The same disjointness/unchanged-refusal rules as tables_pack apply. */
lie_status lie_cuda_gdn_keep_layout(const lie_cuda_gdn_tables_args *, lie_cuda_span,
                                  lie_cuda_gdn_keep_info *, lie_error *);
lie_status lie_cuda_gdn_keep_pack(const lie_cuda_gdn_tables_args *, lie_cuda_span,
                                lie_cuda_span, lie_cuda_span, lie_cuda_gdn_keep_info *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
