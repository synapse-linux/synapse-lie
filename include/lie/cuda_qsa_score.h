/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QSA_SCORE_H
#define LIE_CUDA_QSA_SCORE_H
#include "lie/cuda_qsa.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QSA_SCORE_ABI 1u
enum { LIE_QSA_ROPE_TEXT=0, LIE_QSA_ROPE_OFFSET=1, LIE_QSA_ROPE_AXES=2 };
enum { LIE_QSA_POOL_POSITION=1, LIE_QSA_POOL_NUMERIC=2, LIE_QSA_POOL_ROTARY=4, LIE_QSA_DOT_NUMERIC=8, LIE_QSA_POOL_UPSTREAM=16 };
typedef struct {
    uint32_t abi_version,struct_bytes,rows,capacity,context,budget,rope_mode,section_h,section_w;
    float epsilon;
    void *stream;
    lie_cuda_span position,keys,pooled,queries,scale,inv_freq,rope,delta,scores,pool_status,row_status;
} lie_cuda_qsa_score_args;
typedef struct {
    uint32_t blocks,launch_blocks;
    uint64_t position,keys,pooled,queries,scale,inv_freq,rope,delta,scores,pool_status,row_status;
} lie_cuda_qsa_score_sizes;
/* Fixed supported geometry: ratio4, index dimension128, four query heads,
 * rotary half32. keys BF16[capacity,128], pooled BF16[ceil(capacity/4),128],
 * queries BF16[rows,4,128], scale F32[128], inv_freq F32[32].
 * Position is device U32. Optional offset is device I32[1]; axes are device
 * I32[capacity,3] indexed by ABSOLUTE cache token, including a partial block
 * inherited from the previous chunk. Rotary coordinates must be 0..16777215.
 * No rotary-position history is owned or constructed by this operator.
 * All used spans disjoint/aligned4; unused mode spans must be {NULL,0}. */
lie_status lie_cuda_qsa_score_layout(const lie_cuda_qsa_score_args *,lie_cuda_qsa_score_sizes *,lie_error *);
lie_status lie_cuda_qsa_score_validate(const lie_cuda_qsa_score_args *,lie_cuda_qsa_score_sizes *,lie_error *);
/* Enqueues status reset, pool then scores on one caller stream. No allocation,
 * wait, thread or state commit. Committed pooled prefix is never rewritten;
 * only newly complete blocks may change. Incomplete blocks/padding and dense
 * row scores remain untouched. Pool faults suppress ALL score reads/writes;
 * score faults invalidate the affected row. Candidates on failure are dirty,
 * not publishable. Retain spans until completion; require pool_status[0]==0
 * and ALL row_status[rows]==0 before use/commit. No host wait is necessary
 * before guarded selection on the same stream. Replay resets these statuses. */
lie_status lie_cuda_qsa_score_enqueue(const lie_cuda_qsa_score_args *,lie_error *);
/* A nonzero immutable upstream U32[1] sets pool bit16 and prevents every
 * key/query/pool/score read or write. Span must be disjoint from all used spans. */
lie_status lie_cuda_qsa_score_guard_validate(const lie_cuda_qsa_score_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_qsa_score_guarded_enqueue(const lie_cuda_qsa_score_args *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
