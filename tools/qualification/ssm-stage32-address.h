/* SPDX-License-Identifier: MIT */
/* Private K32 staging coordinates. Original Q8_0 codes/scales stay unchanged. */
#ifndef LIE_QUALIFICATION_SSM_STAGE32_ADDRESS_H
#define LIE_QUALIFICATION_SSM_STAGE32_ADDRESS_H
#include <stdbool.h>
#include <stdint.h>
#include "lie/qwen_ssm_q8_address.h"

static inline bool lie_ssm_stage32_source_offset(uint32_t row_block,
    uint32_t thread, uint32_t part, uint32_t k_block, uint32_t *out) {
  if (!out || row_block > LIE_SSM_Q8_ROWS - 256 || row_block % 256 ||
      thread >= 256 || part != 0 || k_block >= LIE_SSM_Q8_K32) return false;
  const uint64_t block = (uint64_t)(row_block + thread) * LIE_SSM_Q8_K32 + k_block;
  const uint64_t offset = block * LIE_SSM_Q8_BLOCK_BYTES;
  if (offset > LIE_SSM_Q8_BYTES - LIE_SSM_Q8_BLOCK_BYTES) return false;
  *out = (uint32_t)offset;
  return true;
}

#if defined(__HIPCC__)
#define LIE_STAGE32_INLINE __host__ __device__ __forceinline__
#else
#define LIE_STAGE32_INLINE inline
#endif
/* Only after the same borrowed-span gate and the private geometry are accepted.
 * The original pointer remains 64-bit; only its in-tensor byte offset is 32-bit. */
static LIE_STAGE32_INLINE uint32_t lie_ssm_stage32_row_offset(
    uint32_t row_block, uint32_t thread, uint32_t part) {
  return (row_block + thread + part * 256) * LIE_SSM_Q8_K32 * LIE_SSM_Q8_BLOCK_BYTES;
}
static LIE_STAGE32_INLINE uint32_t lie_ssm_stage32_stage_offset(
    uint32_t row_offset, uint32_t k_block, uint32_t thread) {
  (void)thread;
  return row_offset + k_block * LIE_SSM_Q8_BLOCK_BYTES;
}
#undef LIE_STAGE32_INLINE
#endif
