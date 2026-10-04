/* SPDX-License-Identifier: MIT */
#ifndef LIE_TREE_PLAN_H
#define LIE_TREE_PLAN_H
#include "lie/executor.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_TREE_PLAN_ABI 1u
typedef struct { const int32_t *parents; uint32_t rows; } lie_tree_sequence;
typedef struct {
    uint32_t rows,streams,max_rows;
    uint64_t entries_bytes,starts_bytes,workspace_bytes;
} lie_tree_plan_sizes;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,streams,slots,max_rows;
} lie_tree_plan_info;
/* Pure host metadata. Each nonempty sequence has root0/parent=-1; every other
 * parent precedes its child. Concatenated node indices must fit signed32.
 * Layout reads geometry only, not parent values; it changes output on success.
 * This is neither model inference nor a CUDA launch/capacity qualification. */
lie_status lie_tree_plan_layout(const lie_tree_sequence *,uint32_t,lie_tree_plan_sizes *,lie_error *);
/* Build int32 [rows,3] (node,source,destination) and starts[streams+1]. Source
 * -1 is committed root, -2 the previous node, >=0 a saved slot; dest -1 skips
 * saving. Try depth-first then stable (depth,node) order; fewer slots wins,
 * ties retain depth-first. More than32 required slots is refused.
 * No allocation, model arithmetic, thread, device call or host wait. All input
 * loans remain immutable until return. Mutable used prefixes, workspace and
 * info must be aligned and disjoint from each other and all inputs. Error
 * storage is separate caller-owned memory. Every refusal leaves entries,
 * starts and info unchanged; private workspace may change.
 * Caller retains uploaded plans and all pointed-to state until completion.
 * Numerical tree dispatch, pending replay and state publication are separate
 * ownership obligations, not implemented or accepted by this host planner. */
lie_status lie_tree_plan_build(const lie_tree_sequence *,uint32_t,
    int32_t *,size_t,int32_t *,size_t,void *,size_t,lie_tree_plan_info *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
