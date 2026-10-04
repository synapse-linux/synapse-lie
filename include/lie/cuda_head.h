/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_HEAD_H
#define LIE_CUDA_HEAD_H
#include "lie/cuda_hc_prompt.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_HEAD_ABI 1u
enum { LIE_HEAD_UPSTREAM=1u,LIE_HEAD_MIXED=2u,LIE_HEAD_LOGITS=4u };
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_hc_args mixer;
    lie_cuda_qmm_args projection;
    lie_cuda_span upstream_status,status;
} lie_cuda_head_args;
/* Final HC mixer (has_inject=0), then full-vocabulary BF16 projection. Borrows
 * immutable completed residual/PSS and an immutable device U32 upstream flag.
 * Caller selects rows explicitly (including the last PP row); no hidden
 * row selection, state mutation or additional norm. All 24 canonical spans
 * disjoint; projection x/sums alias exactly the mixer's mixed/group sums. */
lie_status lie_cuda_head_validate(const lie_cuda_head_args *,lie_error *);
/* C17 ordered submission. Nonzero upstream skips all numerical reads/writes.
 * Status resets each call; require stream completion AND zero status before
 * sampling. Numerically failed output is a dirty candidate. No allocation,
 * host wait, new thread, sampling or publication. */
lie_status lie_cuda_head_enqueue(const lie_cuda_head_args *,lie_error *);
/* Explicit owner-qualified prompt variant; only this entry permits an
 * omitted mixer UP intermediate. NULL/off profiles retain the released path.
 * Validate every canonical/tiled loan before the first device submission. */
lie_status lie_cuda_head_prompt_validate(const lie_cuda_head_args *,const lie_cuda_hc_prompt_profile *,lie_error *);
lie_status lie_cuda_head_prompt_enqueue(const lie_cuda_head_args *,const lie_cuda_hc_prompt_profile *,lie_error *);
/* Original finish(logits=False): run the final HC readout while leaving the
 * vocabulary projection/output untouched. NULL/off profile retains the old
 * HC path. Validate the full canonical head descriptor before any submission;
 * keep its existing arena/weight loans and caller descriptor unchanged.
 * Final status checks the mixed candidate only, never unused logits. */
lie_status lie_cuda_head_readout_enqueue(const lie_cuda_head_args *,const lie_cuda_hc_prompt_profile *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
