/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_OUTPUT_Q8_ADDRESS_H
#define LIE_QWEN_OUTPUT_Q8_ADDRESS_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "lie/qwen_f16_projection.h"

#define LIE_OUTPUT_Q8_M UINT32_C(2560)
#define LIE_OUTPUT_Q8_K UINT32_C(6144)
#define LIE_OUTPUT_Q8_K32 (LIE_OUTPUT_Q8_K / UINT32_C(32))
#define LIE_OUTPUT_Q8_BYTES (LIE_OUTPUT_Q8_M * LIE_OUTPUT_Q8_K32 * UINT32_C(34))

/* Shared original-Q8 numerical envelope; performance selection is separate. */
static inline bool lie_output_q8_binding_plan(const void *weights,
    const void *input, const void *output, uint32_t n, uint32_t m, uint32_t k,
    lie_qwen_f16_projection_plan *out) {
  const uintptr_t w = (uintptr_t)weights, x = (uintptr_t)input, y = (uintptr_t)output;
  lie_qwen_f16_projection_plan p;
  if (!out || sizeof(uintptr_t) != 8 || !w || w % 2 || !x || x % 16 || !y || y % 16 ||
      n < 1024 || n > 8192 || m != LIE_OUTPUT_Q8_M || k != LIE_OUTPUT_Q8_K ||
      w > UINTPTR_MAX - LIE_OUTPUT_Q8_BYTES ||
      x > UINTPTR_MAX - (uint64_t)n * k * 2 ||
      y > UINTPTR_MAX - (uint64_t)n * m * 4 ||
      !lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_DENSE_Q8, n, m, k, &p) ||
      p.route != LIE_QWEN_F16_EIGHT_ROWS || p.threads != 256 || p.grid_y != 10 ||
      p.grid_x != (n + 127) / 128) return false;
  *out = p;
  return true;
}

static inline bool lie_output_q8_checked_offset(uint32_t row_block, uint32_t thread,
    uint32_t part, uint32_t k_block, uint32_t *out) {
  if (!out || row_block > LIE_OUTPUT_Q8_M - 256 || row_block % 256 || thread >= 256 ||
      part >= 2 || k_block >= LIE_OUTPUT_Q8_K32 || k_block % 2) return false;
  const uint32_t row = row_block + thread / 2 + part * 128;
  const uint32_t offset = (row * LIE_OUTPUT_Q8_K32 + k_block + thread % 2) * 34;
  if (offset > LIE_OUTPUT_Q8_BYTES - 34) return false;
  *out = offset;
  return true;
}

#if defined(__HIPCC__)
#define LIE_OUTPUT_Q8_HD __host__ __device__ __forceinline__
#else
#define LIE_OUTPUT_Q8_HD inline
#endif
/* Reached only after the checked M2560/K6144 admission; no pointer narrowing. */
static LIE_OUTPUT_Q8_HD uint32_t lie_output_q8_row_offset(
    uint32_t row_block, uint32_t thread, uint32_t part) {
  return (row_block + thread / 2 + part * 128) * LIE_OUTPUT_Q8_K32 * 34;
}
static LIE_OUTPUT_Q8_HD uint32_t lie_output_q8_stage_offset(
    uint32_t row_offset, uint32_t k_block, uint32_t thread) {
  return row_offset + (k_block + thread % 2) * 34;
}
#undef LIE_OUTPUT_Q8_HD
#ifdef __cplusplus
extern "C" {
#endif
/* Exact measured prefill envelope. Refusal leaves the plan untouched and the
 * numerical caller uses its retained native route. No model or device access. */
bool lie_qwen_output_q8_buffer_plan(bool qualified, const void *weights,
    const void *input, const void *output, size_t rows, size_t m, size_t k,
    lie_qwen_f16_projection_plan *out);
#ifdef __cplusplus
}
#endif

#endif
