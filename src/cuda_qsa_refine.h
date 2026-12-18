/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QSA_REFINE_H
#define LIE_CUDA_QSA_REFINE_H
#include "lie/cuda_qsa.h"
#include "lie/cuda_qsa_score.h"
#define LIE_CUDA_QSA_REFINE_ABI 1u
/* Private joint operation. score.scores is unpublished scratch: approximate
 * then optional lower bounds/packed interval prefixes, negative sentinels or retained
 * packed prefixes beside canonical candidates, or dirty
 * on fault. absolute is also unpublished scratch: absolute-product sums may be
 * replaced by outward upper endpoints inside the private filter. Only the
 * final select outputs are publishable after successful drain and all status
 * checks. Existing public score/selection APIs and their contracts are intact. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_qsa_score_args score;
    lie_cuda_qsa_select_args select;
    lie_cuda_span upstream,absolute,unsafe,candidates,candidate_counts,routes;
} lie_cuda_qsa_refine_args;
typedef struct {
    uint64_t absolute,unsafe,candidates,candidate_counts,routes,total_bytes;
} lie_cuda_qsa_refine_sizes;
/* Native max256 rows / ratio4 / top512 only; all borrowed spans disjoint,
 * except deliberately identical score/select position and score scratch.
 * No allocation, worker, host wait or state commit. Keep every loan until
 * stream drain after success, cancellation or any partial enqueue failure. */
lie_status lie_cuda_qsa_refine_layout(const lie_cuda_qsa_refine_args *,
    lie_cuda_qsa_refine_sizes *,lie_error *);
lie_status lie_cuda_qsa_refine_validate(const lie_cuda_qsa_refine_args *,
    lie_cuda_qsa_refine_sizes *,lie_error *);
/* Prepare the kernel's dynamic shared-memory limit on the current device
 * before graph capture. Returns available=0 for an unsupported device. */
lie_status lie_cuda_qsa_refine_prepare(uint32_t *available,lie_error *);
lie_status lie_cuda_qsa_refine_enqueue(const lie_cuda_qsa_refine_args *,lie_error *);
#endif
