/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_HC_BRANCH_H
#define LIE_CUDA_QWEN4EXP_HC_BRANCH_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN4EXP_HC_BRANCH_ABI 2u
typedef struct {
    uint32_t abi_version,struct_bytes,rows;
    lie_cuda_qmm_mode mode;
    void *stream;
    lie_cuda_span h,hout,pss,inject,branch,fault;
} lie_cuda_qwen4exp_hc_branch_args;
typedef struct {
    uint64_t h,hout,pss,inject,branch,fault;
} lie_cuda_qwen4exp_hc_branch_sizes;
/* TensorFold single-branch HC write-back for recurrent and QSA outputs.
 * Preserves BF16 branch*inject and residual rounding, then writes ordered
 * F32 group sums. H/HOUT may alias exactly. A nonzero immutable device fault
 * suppresses all reads and writes. Caller retains all loans through completion. */
lie_status lie_cuda_qwen4exp_hc_branch_plan(
    const lie_cuda_qwen4exp_hc_branch_args *,lie_cuda_qwen4exp_hc_branch_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_hc_branch_validate(
    const lie_cuda_qwen4exp_hc_branch_args *,lie_cuda_qwen4exp_hc_branch_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_hc_branch_enqueue(
    const lie_cuda_qwen4exp_hc_branch_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
