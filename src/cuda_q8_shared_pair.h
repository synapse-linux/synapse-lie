/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_Q8_SHARED_PAIR_H
#define LIE_CUDA_Q8_SHARED_PAIR_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_Q8_SHARED_PAIR_M 2048u
#define LIE_Q8_SHARED_PAIR_N 640u
#define LIE_Q8_SHARED_PAIR_K 2560u
#define LIE_Q8_SHARED_PAIR_RAW_BYTES (UINT64_C(640) * 80u * 34u)
#define LIE_Q8_SHARED_PAIR_OPERAND_BYTES (UINT64_C(1280) * 2560u * 2u)
#define LIE_Q8_SHARED_PAIR_INPUT_BYTES (UINT64_C(2048) * 2560u * 2u)
#define LIE_Q8_SHARED_PAIR_LOGIT_BYTES (UINT64_C(2048) * 1280u * 4u)
#define LIE_Q8_SHARED_PAIR_OUTPUT_BYTES (UINT64_C(2048) * 640u * 2u)
#define LIE_Q8_SHARED_PAIR_WORKSPACE_BYTES (UINT64_C(32) * 1024u * 1024u)

typedef struct {
    void *handle;
    void *stream;
    lie_cuda_span operands, input, logits, activation, workspace, guard;
    float swiglu_limit;
} lie_cuda_q8_shared_pair_args;

/* Fixed M2048/N640/K2560 prefill leaf. An owner serializes the handle and
 * retains every loan on one stream through completion, including failure.
 * Prepare reads original Q8_0 and writes one immutable BF16 gate/up view.
 * Forward uses caller-owned BF16 input and activation directly. The optional
 * sticky device flag suppresses the activation store. Scratch may be written.
 * Close follows stream drainage. A partially created handle stays owned. */
lie_status lie_cuda_q8_shared_pair_handle_create(void **, lie_error *);
lie_status lie_cuda_q8_shared_pair_handle_close(void **, lie_error *);
lie_status lie_cuda_q8_shared_pair_prepare(lie_cuda_span gate, lie_cuda_span up,
    lie_cuda_span operands, void *stream, lie_error *);
lie_status lie_cuda_q8_shared_pair_enqueue(const lie_cuda_q8_shared_pair_args *, lie_error *);

#ifdef __cplusplus
}
#endif
#endif
