/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GDN_ROUND_H
#define LIE_CUDA_GDN_ROUND_H
#include "lie/cuda_gdn_io.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_GDN_ROUND_ABI 1u
typedef struct {
    uint32_t abi_version, struct_bytes;
    lie_cuda_gdn_io_args front;
    lie_cuda_gdn_tree_args tree;
    lie_cuda_gdn_io_args back;
} lie_cuda_gdn_round_args;
/* Original gdn_multi.block: front -> tree(previous accepted pending fold,
 * current-window computation) -> back. One shared owner stream/guard, F32 QK,
 * table mode, no chain save_final. The whole descriptor is validated before
 * the first submission. This preserves scheduling order without GPU waits,
 * allocation, extra threads, CPU model arithmetic or HTTP dependency.
 * The owner seals/retains tables and both pending/current scratch banks,
 * retires accepted pending folds and publishes current acceptance after event
 * completion. Partial device failure is not rollback of in-place old folds:
 * poison/drain the owner and retain every loan. This low-level numerical
 * composition does not itself implement accepted-row publication. */
lie_status lie_cuda_gdn_round_validate(const lie_cuda_gdn_round_args *, lie_error *);
lie_status lie_cuda_gdn_round_guard_validate(const lie_cuda_gdn_round_args *, lie_cuda_span, lie_error *);
/* Preflight original front -> allocate exact-row Y -> tree -> back. Both Y
 * views must be genuinely empty; all already available operands, state,
 * weights and cross-stage aliases are checked. This cannot enqueue a tree;
 * its actual Y must pass the complete existing validator before submission. */
lie_status lie_cuda_gdn_round_factory_validate(const lie_cuda_gdn_round_args *,lie_error *);
lie_status lie_cuda_gdn_round_factory_guard_validate(const lie_cuda_gdn_round_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_gdn_round_enqueue(const lie_cuda_gdn_round_args *, lie_error *);
lie_status lie_cuda_gdn_round_guard_enqueue(const lie_cuda_gdn_round_args *, lie_cuda_span, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
