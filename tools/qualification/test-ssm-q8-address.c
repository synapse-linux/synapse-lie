/* SPDX-License-Identifier: MIT */
#include "ssm-q8-address.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
  assert(LIE_SSM_Q8_BYTES==44564480);
  unsigned char *seen=calloc(LIE_SSM_Q8_ROWS*LIE_SSM_Q8_K32,1);
  assert(seen);
  uint64_t blocks=0,words=0;
  for (uint32_t rb=0;rb<16384;rb+=256) for (uint32_t kb=0;kb<80;kb+=2)
    for (uint32_t t=0;t<256;++t) for (uint32_t p=0;p<2;++p) {
      uint32_t offset=UINT32_MAX;
      assert(lie_ssm_q8_source_offset(rb,t,p,kb,&offset));
      const uint64_t row=rb+((uint64_t)p*256+t)/2;
      const uint64_t expected=(row*80+kb+((uint64_t)p*256+t)%2)*34;
      assert(expected==offset && offset%2==0 && offset+34<=LIE_SSM_Q8_BYTES);
      assert(seen[offset/34]++==0);
      assert(offset+2+16==offset+18 && offset+18+16==offset+34);
      ++blocks;words+=3;
    }
  for (size_t i=0;i<LIE_SSM_Q8_ROWS*LIE_SSM_Q8_K32;++i) assert(seen[i]==1);
  free(seen);
  const uint32_t bad[][4]={{1,0,0,0},{16384,0,0,0},{16129,0,0,0},
    {UINT32_MAX,0,0,0},{0,256,0,0},{0,UINT32_MAX,0,0},{0,0,2,0},
    {0,0,UINT32_MAX,0},{0,0,0,1},{0,0,0,79},{0,0,0,80},{0,0,0,UINT32_MAX}};
  unsigned refused=0;
  for (size_t i=0;i<sizeof(bad)/sizeof(*bad);++i) {
    uint32_t result=0xfedcba98;
    assert(!lie_ssm_q8_source_offset(bad[i][0],bad[i][1],bad[i][2],bad[i][3],&result));
    assert(result==0xfedcba98);++refused;
  }
  assert(!lie_ssm_q8_source_offset(0,0,0,0,NULL));++refused;
  for (uintptr_t at=0x10000000;at<0x10000010;at+=2)
    assert(lie_ssm_q8_source_span((const void *)at,LIE_SSM_Q8_BYTES));
  assert(!lie_ssm_q8_source_span(NULL,LIE_SSM_Q8_BYTES));
  assert(!lie_ssm_q8_source_span((const void *)(uintptr_t)0x10000001,LIE_SSM_Q8_BYTES));
  assert(!lie_ssm_q8_source_span((const void *)(uintptr_t)0x10000000,LIE_SSM_Q8_BYTES-1));
  assert(!lie_ssm_q8_source_span((const void *)(uintptr_t)0x10000000,LIE_SSM_Q8_BYTES+1));
  assert(!lie_ssm_q8_source_span((const void *)(UINTPTR_MAX-1),LIE_SSM_Q8_BYTES));
  printf("{\"GPU_used\":false,\"unique_Q8_blocks\":%" PRIu64 ",\"scale_code_loads\":%" PRIu64 ",\"byte_extent\":%u,\"offset_refusals\":%u,\"unaligned_base_phases\":8}\n",blocks,words,LIE_SSM_Q8_BYTES,refused);
  return 0;
}
