/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MOE_MIXED_H
#define LIE_CUDA_MOE_MIXED_H
#include "lie/cuda_moe.h"
#include "lie/cuda_hc.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MOE_MIXED_ABI 1u
typedef struct {
    uint32_t hc_streams;
    lie_cuda_span residual,pss,inject;
} lie_cuda_moe_mixed_window;
typedef struct {
    uint32_t abi_version,struct_bytes,prefill_rows,decode_rows;
    const lie_cuda_moe_args *joined;
    lie_cuda_span decode_input,guard;
    lie_cuda_moe_mixed_window decode,prefill;
} lie_cuda_moe_mixed_args;
typedef struct {
    lie_cuda_hc_writeback_args decode,prefill;
    lie_cuda_span fault;
} lie_cuda_moe_mixed_result;
/* Original compute_mixed expert boundary: joined.x already contains the
 * prompt prefix; copy the decode mixed rows into its tail, then route and run
 * the grouped BF16 experts once for Rp+Rd. No combine/writeback here. Pending
 * consumers borrow Y/W prefix for prefill, tail for decode, with each window's
 * own injection, residual and PSS. Fault is joined.plan.counts[2].
 * Validation covers both windows, copy, whole joined workspace, immutable
 * guard and disjoint HOST output before submission. Output stays unchanged on
 * refusal/partial failure. No allocation/wait/event/worker or state commit.
 * Caller owns original pre-MoE readiness and the common validation guard;
 * retains descriptors and every window/workspace loan through the next HC or
 * terminal consumer and actual completion/drain. This is a numerical stage,
 * not a collective scheduler, whole model, sampling or acceptance owner. */
lie_status lie_cuda_moe_mixed_validate(const lie_cuda_moe_mixed_args *,lie_cuda_moe_mixed_result *,lie_error *);
lie_status lie_cuda_moe_mixed_enqueue(const lie_cuda_moe_mixed_args *,lie_cuda_moe_mixed_result *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
