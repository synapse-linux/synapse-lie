/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QSA_REFINE_ARENA_H
#define LIE_CUDA_QSA_REFINE_ARENA_H
#include "cuda_qsa_refine.h"
#include "lie/cuda_qmm.h"
/* Private owned-model composition, not a public approximate-score primitive.
 * The workspace planner allocates/account-charges this entire real arena as
 * its QSA score request. Only the logical score prefix is passed to numerical
 * stages. The tail contains disjoint refinement loans. No ABI/extra allocation,
 * cache loan extension, host wait, or ownership transfer is hidden by binding.
 * Keep the whole arena alive through stream drain, including failed enqueue.
 * The retained-prefix build's private selection policy starts at 131328;
 * other builds retain 196608. Exact 128K and decode are outside both policies.
 * LIE_CUDA_QSA_RETAINED_ENVELOPE is propagated by the contract target, so
 * planner, dispatcher and contract tests share the same compiled policy. */
/* The separate native128K diagnostic admits only256-row98304..131072 aligned
 * contexts through the shared private shape predicate; it is OFF by default. */
int lie_cuda_qsa_refine_prefill_regime(uint32_t mode,uint32_t rows,
    uint32_t context,uint32_t capacity);
lie_status lie_cuda_qsa_refine_arena_layout(const lie_cuda_qsa_score_args *,
    const lie_cuda_qsa_select_args *,uint64_t *,lie_error *);
lie_status lie_cuda_qsa_refine_arena_bind(const lie_cuda_qsa_score_args *,
    const lie_cuda_qsa_select_args *,lie_cuda_span,
    lie_cuda_qsa_refine_args *,lie_error *);
#endif
