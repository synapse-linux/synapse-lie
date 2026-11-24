/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_INPUT_BUFFER_OFFSET_H
#define LIE_QUALIFICATION_SSM_INPUT_BUFFER_OFFSET_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#define LIE_SSM_INPUT_K UINT32_C(2560)
#define LIE_SSM_INPUT_ROW_BYTES (LIE_SSM_INPUT_K*UINT32_C(2))
#if defined(__HIPCC__)
#define LIE_SSM_INPUT_HD __host__ __device__ __forceinline__
#else
#define LIE_SSM_INPUT_HD inline
#endif
/* One coordinate implementation is used by device loads and checked CPU plans. */
static LIE_SSM_INPUT_HD uint32_t lie_ssm_input_token(uint32_t block,uint32_t thread) {
  return block+thread/2;
}
static LIE_SSM_INPUT_HD uint32_t lie_ssm_input_row_bytes(uint32_t token) {
  return token*LIE_SSM_INPUT_ROW_BYTES;
}
static LIE_SSM_INPUT_HD uint32_t lie_ssm_input_vector_offset(
    uint32_t row,uint32_t k_block,uint32_t word) {
  return row+k_block*64+word*16;
}
#undef LIE_SSM_INPUT_HD
static inline bool lie_ssm_input_span(const void *input,uint32_t rows) {
  const uintptr_t p=(uintptr_t)input;
  return sizeof(uintptr_t)==8 && p && p%16==0 && rows>=1024 && rows<=8192 &&
      p<=UINTPTR_MAX-(uint64_t)rows*LIE_SSM_INPUT_ROW_BYTES;
}
static inline bool lie_ssm_input_offset(uint32_t rows,uint32_t token_block,
    uint32_t thread,uint32_t k_stage,uint32_t word,uint32_t *out,bool *live) {
  if(!out||!live||rows<1024||rows>8192||token_block%128||
     token_block>=(rows+127)/128*128||thread>=256||k_stage>=80||k_stage%2||word>=4)
    return false;
  const uint32_t token=lie_ssm_input_token(token_block,thread);
  const uint32_t offset=lie_ssm_input_vector_offset(lie_ssm_input_row_bytes(token),k_stage+thread%2,word);
  *out=offset;*live=token<rows;return true;
}
#endif
