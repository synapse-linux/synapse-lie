/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_SSM_Q8_ADDRESS_H
#define LIE_QWEN_SSM_Q8_ADDRESS_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define LIE_SSM_Q8_ROWS UINT32_C(16384)
#define LIE_SSM_Q8_K32 UINT32_C(80)
#define LIE_SSM_Q8_BLOCK_BYTES UINT32_C(34)
#define LIE_SSM_Q8_BYTES (LIE_SSM_Q8_ROWS * LIE_SSM_Q8_K32 * LIE_SSM_Q8_BLOCK_BYTES)
#define LIE_SSM_Q8_GFX1151_RESOURCE_FLAGS UINT32_C(0x31004000)

/* Exact existing native BM256/BK2 ownership, expressed as a bounded byte offset.
 * This is only the private qualification envelope, not a general model selector.
 * Refusal leaves the caller's output unchanged. */
static inline bool lie_ssm_q8_source_offset(uint32_t row_block,uint32_t thread,
    uint32_t part,uint32_t k_block,uint32_t *out) {
  if (!out || row_block > LIE_SSM_Q8_ROWS-256 || row_block%256 || thread>=256 ||
      part>=2 || k_block>=LIE_SSM_Q8_K32 || k_block%2) return false;
  const uint32_t row=row_block+thread/2+part*128;
  const uint32_t offset=(row*LIE_SSM_Q8_K32+k_block+thread%2)*LIE_SSM_Q8_BLOCK_BYTES;
  if (offset>LIE_SSM_Q8_BYTES-LIE_SSM_Q8_BLOCK_BYTES) return false;
  *out=offset;
  return true;
}

static inline bool lie_ssm_q8_source_span(const void *base,size_t bytes) {
  const uintptr_t address=(uintptr_t)base;
  return sizeof(uintptr_t)==8 && address && address%2==0 && bytes==LIE_SSM_Q8_BYTES &&
      address<=UINTPTR_MAX-bytes;
}

/* Input/output vectors retain the native16byte contract. Unqualified
 * numerical callers use their original fallback, never an invented alignment. */
static inline bool lie_ssm_q8_io_aligned(const void *input,const void *conv,
    const void *history,const void *qkv,const void *convolved) {
  return input && conv && history && qkv && convolved &&
      !((uintptr_t)input%16) && !((uintptr_t)conv%16) &&
      !((uintptr_t)history%16) && !((uintptr_t)qkv%16) &&
      !((uintptr_t)convolved%16);
}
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
