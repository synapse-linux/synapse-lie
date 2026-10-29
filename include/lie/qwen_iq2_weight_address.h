/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_IQ2_WEIGHT_ADDRESS_H
#define LIE_QWEN_IQ2_WEIGHT_ADDRESS_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define LIE_IQ2_WEIGHT_M UINT32_C(640)
#define LIE_IQ2_WEIGHT_K UINT32_C(2560)
#define LIE_IQ2_WEIGHT_ROW_BYTES UINT32_C(660)
#define LIE_IQ2_WEIGHT_EXPERT_BYTES UINT32_C(422400)
#define LIE_IQ2_WEIGHT_RESOURCE_FLAGS UINT32_C(0x31004000)

typedef struct { uint32_t scale, codes; } lie_iq2_weight_offsets;

/* Original66-byte IQ2_XXS blocks. Refusal leaves output unchanged. This
 * checks coordinates only; allocation and descriptor ownership remain with
 * the caller and are not proved by a pointer value or a compiler test. */
static inline bool lie_iq2_weight_offsets_make(uint32_t feature,uint32_t thread,
    uint32_t stage,lie_iq2_weight_offsets *out) {
  if(!out || feature>512 || feature%128 || thread>=256 || stage>=80 || stage%2)
    return false;
  const uint32_t group=stage+thread%2;
  const uint32_t scale=(feature+thread/2)*LIE_IQ2_WEIGHT_ROW_BYTES+group/8*66;
  const uint32_t codes=scale+2+group%8*8;
  if(scale>LIE_IQ2_WEIGHT_EXPERT_BYTES-2 || codes>LIE_IQ2_WEIGHT_EXPERT_BYTES-8)
    return false;
  const lie_iq2_weight_offsets value={scale,codes};
  *out=value;return true;
}

#if defined(__HIPCC__)
#define LIE_IQ2_ADDRESS_HD __host__ __device__ __forceinline__
#else
#define LIE_IQ2_ADDRESS_HD inline
#endif
/* Device arithmetic after the private fixed M640/K2560 envelope. The expert
 * base remains64-bit; only the independently bounded relative offset narrows. */
static LIE_IQ2_ADDRESS_HD uint32_t lie_iq2_weight_row_offset(uint32_t feature,
    uint32_t thread) {
  return (feature+thread/2)*LIE_IQ2_WEIGHT_ROW_BYTES;
}
static LIE_IQ2_ADDRESS_HD uint32_t lie_iq2_weight_scale_offset(uint32_t row,
    uint32_t group) { return row+group/8*66; }
static LIE_IQ2_ADDRESS_HD uint32_t lie_iq2_weight_code_offset(uint32_t scale,
    uint32_t group) { return scale+2+group%8*8; }
#undef LIE_IQ2_ADDRESS_HD
#endif
