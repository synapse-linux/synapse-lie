/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_B_STRIPED_MAP_H
#define LIE_QUALIFICATION_SSM_B_STRIPED_MAP_H
#include <stdbool.h>
#include <stdint.h>
#if defined(__HIPCC__)
#define LIE_SSM_B_MAP_INLINE __host__ __device__ __forceinline__
#else
#define LIE_SSM_B_MAP_INLINE static inline
#endif
typedef struct lie_ssm_b_word_task {
  uint32_t token,k32,word;
} lie_ssm_b_word_task;
/* Fixed BM256/BN128/BK2/block256 owner: tid<256,piece<4. Each task
 * transports one original 16-byte word. All 1024 tasks cover the B panel
 * exactly once; the downstream LDS layout remains the native layout. */
LIE_SSM_B_MAP_INLINE lie_ssm_b_word_task lie_ssm_b_striped_task(
    uint32_t tid,uint32_t piece) {
  const uint32_t i=tid+piece*256u;
  const lie_ssm_b_word_task task={i/8u,(i%8u)/4u,i%4u};
  return task;
}
/* k_stage is an even K32 stage in0..78. False tails preserve offset;
 * callers must publish the native all-zero word and never dereference it. */
LIE_SSM_B_MAP_INLINE bool lie_ssm_b_striped_offset(uint32_t token_base,
    uint32_t tid,uint32_t piece,uint32_t k_stage,uint64_t rows,uint64_t *offset) {
  const lie_ssm_b_word_task t=lie_ssm_b_striped_task(tid,piece);
  const uint64_t token=(uint64_t)token_base+t.token;
  if(token>=rows)return false;
  *offset=token*2560u+((uint64_t)k_stage+t.k32)*32u+t.word*8u;
  return true;
}
#undef LIE_SSM_B_MAP_INLINE
#endif
