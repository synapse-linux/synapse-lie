/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_ATTN_PREP_H
#define LIE_CUDA_ATTN_PREP_H
#include "lie/cuda_qsa_score.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_ATTN_PREP_ABI 1u
enum { LIE_ATTN_PREP_POSITION=1,LIE_ATTN_PREP_NUMERIC=2,LIE_ATTN_PREP_ROTARY=4,LIE_ATTN_PREP_SCALE=8,LIE_ATTN_PREP_UPSTREAM=16 };
typedef struct {
    uint32_t abi_version,struct_bytes,rows,capacity,context,bits,rope_mode,section_h,section_w;
    float epsilon;
    void *stream;
    lie_cuda_span position,projected,q_scale,k_scale,i_scale,inv_freq,rope,delta;
    lie_cuda_span q,k,v,k_scales,v_scales,iq,index_keys,status;
} lie_cuda_attn_prep_args;
typedef struct {
    uint64_t position,projected,q_scale,k_scale,i_scale,inv_freq,rope,delta;
    uint64_t q,k,v,k_scales,v_scales,iq,index_keys,status;
} lie_cuda_attn_prep_sizes;
/* Supported geometry: Q24/KV2/D256, index Q4/K1/D128, rotary half32.
 * projected BF16[rows,13952]: Q/gate pairs, K, V, index queries, raw index K.
 * q BF16[rows,24,256], iq BF16[rows,4,128], index_keys BF16[capacity,128].
 * bits=0: k/v BF16[capacity,2,256], no scale spans.
 * bits=8: k/v I8[capacity,2,256], scales F16[capacity,2,8]. Queries ride H32.
 * bits=4: k/v U8[capacity,2,128], low nibble first; same F16 scales and H32.
 * Norm scales F32[256/256/128], inv_freq F32[32]. Optional rotary history is
 * I32[capacity,3] at absolute cache positions; offset is I32[1]. As in QSA,
 * positions must fit 0..16777215, unused spans empty, all used spans aligned4
 * and disjoint. Gate channels are not read/validated by this preparation. */
lie_status lie_cuda_attn_prep_layout(const lie_cuda_attn_prep_args *,lie_cuda_attn_prep_sizes *,lie_error *);
lie_status lie_cuda_attn_prep_validate(const lie_cuda_attn_prep_args *,lie_cuda_attn_prep_sizes *,lie_error *);
/* Reset scalar device status then enqueue only: no wait, allocation, thread or
 * frontier commit. Only cache rows [position,position+rows) may change. Failed
 * heads remain untouched; other heads may have produced dirty candidates.
 * Require successful completion and status==0 before any use/commit. Retain
 * all spans through completion even after cancellation/partial enqueue error.
 * Pass status to guarded QSA scoring on the same stream; no CPU wait required. */
lie_status lie_cuda_attn_prep_enqueue(const lie_cuda_attn_prep_args *,lie_error *);
/* Immutable disjoint aligned U32. Nonzero skips all operand reads and candidate
 * writes and publishes LIE_ATTN_PREP_UPSTREAM. Zero preserves ordinary numerics. */
lie_status lie_cuda_attn_prep_guard_validate(const lie_cuda_attn_prep_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_prep_guard_enqueue(const lie_cuda_attn_prep_args *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
