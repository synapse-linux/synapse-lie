/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_GEMM_H
#define LIE_QWEN_GEMM_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed Q8_0 weights and the existing tiled Q8 activation format. This is
 * launch policy only; it neither allocates nor changes quantization/precision. */
typedef enum lie_qwen_q8_gemm_operation {
    LIE_QWEN_Q8_GEMM,
    LIE_QWEN_Q8_HC_DOWN,
    LIE_QWEN_Q8_SHARED_PAIR
} lie_qwen_q8_gemm_operation;
typedef enum lie_qwen_q8_gemm_route {
    LIE_QWEN_Q8_SHORT,
    LIE_QWEN_Q8_NARROW,
    LIE_QWEN_Q8_WIDE,
    LIE_QWEN_Q8_WAVE64,
    LIE_QWEN_Q8_PAIR
} lie_qwen_q8_gemm_route;
typedef struct lie_qwen_q8_gemm_plan {
    lie_qwen_q8_gemm_route route;
    uint32_t grid_x,grid_y;
} lie_qwen_q8_gemm_plan;
/* Refuses invalid/overflowing geometry; leaves *out unchanged on refusal.
 * Signed-int dimensions match the preserved numerical kernel's index range. */
bool lie_qwen_q8_gemm_plan_make(lie_qwen_q8_gemm_operation operation,
    size_t batch,size_t m,size_t k,lie_qwen_q8_gemm_plan *out);
#ifdef __cplusplus
}
#endif
#endif
