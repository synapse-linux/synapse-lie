/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_Q8_NATIVE_OFFSET_H
#define LIE_QUALIFICATION_SSM_Q8_NATIVE_OFFSET_H
#include "ssm-q8-address.h"
#if defined(__HIPCC__)
#define LIE_SSM_OFFSET_HD __host__ __device__ __forceinline__
#else
#define LIE_SSM_OFFSET_HD inline
#endif

/* Unchecked device arithmetic, only after the private C17 entry accepts the
 * exact M16384/K2560/BM256/BK2 envelope. No pointer narrowing or alignment hint.
 * The exhaustive CPU test compares this reached expression with the checked
 * R575 oracle and the original independent 64-bit coordinates. */
static LIE_SSM_OFFSET_HD uint32_t lie_ssm_q8_native_row_offset(
    uint32_t row_block,uint32_t thread,uint32_t part) {
  return (row_block+thread/2+part*128)*LIE_SSM_Q8_K32*LIE_SSM_Q8_BLOCK_BYTES;
}
static LIE_SSM_OFFSET_HD uint32_t lie_ssm_q8_native_stage_offset(
    uint32_t row_offset,uint32_t k_block,uint32_t thread) {
  return row_offset+(k_block+thread%2)*LIE_SSM_Q8_BLOCK_BYTES;
}
#undef LIE_SSM_OFFSET_HD
#endif
