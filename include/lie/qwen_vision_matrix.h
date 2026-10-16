/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_VISION_MATRIX_H
#define LIE_QWEN_VISION_MATRIX_H
#include "lie/matrix_runtime.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_VISION_ALGORITHMS 16u
#define LIE_QWEN_VISION_HEADS 16u
#define LIE_QWEN_VISION_HEAD_DIM 72u
/* Separate numerical domain from the text-matrix variants. */
enum {LIE_QWEN_VISION_LT=0x5601,LIE_QWEN_VISION_BLAS,LIE_QWEN_VISION_QK,LIE_QWEN_VISION_PV};
typedef struct {bool supported;size_t workspace_bytes;} lie_qwen_vision_candidate;
/* Exact selected vision preferred-rank/first-usable policy. No tuning,
 * database, vendor types or trial execution. Output unchanged on refusal. */
lie_status lie_qwen_vision_algorithm(uint32_t rows,uint32_t m,uint32_t k,
    const lie_qwen_vision_candidate *,size_t count,size_t workspace_capacity,
    size_t *selected,lie_error *);
lie_status lie_qwen_vision_gemm(lie_matrix_runtime *,const void *weights,
    const void *input,float *output,uint32_t rows,uint32_t m,uint32_t k,lie_error *);
lie_status lie_qwen_vision_attention_qk(lie_matrix_runtime *,const void *keys,
    const void *queries,float *scores,uint32_t count,uint32_t rows,lie_error *);
lie_status lie_qwen_vision_attention_pv(lie_matrix_runtime *,const void *values,
    const void *probabilities,float *output,uint32_t count,uint32_t rows,lie_error *);
/* Synchronous optional compatibility observer. Names are borrowed only during
 * this callback. It must not throw/reenter. No per-call observer by default. */
typedef struct {
    uint32_t rows,m,k;
    int algorithm_index;
    const char *solution_name,*kernel_name;
    bool cache_hit;
} lie_qwen_vision_matrix_trace;
typedef void (*lie_qwen_vision_matrix_observe)(void *,const lie_qwen_vision_matrix_trace *);
#ifdef __cplusplus
}
#endif
#endif
