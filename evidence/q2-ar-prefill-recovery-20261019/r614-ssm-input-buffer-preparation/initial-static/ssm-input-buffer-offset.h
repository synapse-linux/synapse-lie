/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_INPUT_BUFFER_OFFSET_H
#define LIE_QUALIFICATION_SSM_INPUT_BUFFER_OFFSET_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#define LIE_SSM_INPUT_K UINT32_C(2560)
#define LIE_SSM_INPUT_ROW_BYTES (LIE_SSM_INPUT_K*UINT32_C(2))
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
  const uint32_t token=token_block+thread/2;
  const uint32_t offset=token*LIE_SSM_INPUT_ROW_BYTES+(k_stage+thread%2)*64+word*16;
  *out=offset;*live=token<rows;return true;
}
#endif
