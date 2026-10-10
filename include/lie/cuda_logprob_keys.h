/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_LOGPROB_KEYS_H
#define LIE_CUDA_LOGPROB_KEYS_H
#include "lie/cuda_logprob_pointwise.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_LOGPROB_KEYS_ABI 1u
enum {LIE_LKEY_VALUES,LIE_LKEY_RAW_BITS,LIE_LKEY_ZERO_MASK,LIE_LKEY_ZERO_SCALAR,LIE_LKEY_BITS,
    LIE_LKEY_NEGATIVE_MASK,LIE_LKEY_INVERTED,LIE_LKEY_XORED,LIE_LKEY_ORDER_PRE,LIE_LKEY_ORDERED,
    LIE_LKEY_TOKEN_IDS,LIE_LKEY_SHIFTED,LIE_LKEY_REVERSE_IDS,LIE_LKEY_KEYS,LIE_LKEY_ROLES};
typedef struct {
    uint32_t abi_version,struct_bytes,rows,columns;
    void *stream;
    lie_cuda_span logits,roles[LIE_LKEY_ROLES],guard;
} lie_cuda_logprob_keys_args;
typedef struct {
    uint32_t rows,columns,original_width,operations;
    uint64_t input_bytes,bytes[LIE_LKEY_ROLES];
    /* Inclusive queue operation interval. Same-queue reuse only after the
     * preceding last consumer. Outputs kept through the remainder of capture
     * use last=14 (after this chain); no hidden HOST/GPU completion implied. */
    uint32_t first[LIE_LKEY_ROLES],last[LIE_LKEY_ROLES];
} lie_cuda_logprob_keys_sizes;
/* Original cuda.logprobs integer-key expression, fourteen SEPARATE original
 * operations in Python evaluation order. F32.view(I32) has no kernel; the
 * following I32->I64 conversion is retained. The scalar WHERE overload creates
 * a CUDA I64 zero via original fill_, then opaque ternary WHERE. Original
 * signed-zero canonicalization, sign ordering, shift, reverse token-id tie
 * break and column broadcast follow unchanged. No fused numerical worklet.
 * Source/role loans retain original named tensors through capture; temporary
 * roles may share storage ONLY when these queue intervals do not intersect. */
lie_status lie_cuda_logprob_keys_plan(uint32_t,uint32_t,lie_cuda_logprob_keys_sizes *,lie_error *);
/* Validate the WHOLE program and lifetime aliasing before first submission. */
lie_status lie_cuda_logprob_keys_validate(const lie_cuda_logprob_keys_args *,lie_cuda_logprob_keys_sizes *,lie_error *);
/* Nonblocking shared C17 submission, existing queue/guard and caller-owned
 * loans. Partial submission failure retains all loans for checked retirement;
 * no allocation/query/readback/wait/event/worker or collector/state mutation. */
lie_status lie_cuda_logprob_keys_enqueue(const lie_cuda_logprob_keys_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
