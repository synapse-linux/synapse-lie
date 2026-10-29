/* SPDX-License-Identifier: MIT */
#include "ssm-q8-native-offset.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>

int main(void) {
  uint64_t checks=0;
  for(uint32_t rb=0;rb<16384;rb+=256)
    for(uint32_t tid=0;tid<256;++tid)
      for(uint32_t p=0;p<2;++p)
        for(uint32_t kb=0;kb<80;kb+=2) {
          uint32_t expected=UINT32_MAX;
          assert(lie_ssm_q8_source_offset(rb,tid,p,kb,&expected));
          const uint32_t row=lie_ssm_q8_native_row_offset(rb,tid,p);
          const uint32_t got=lie_ssm_q8_native_stage_offset(row,kb,tid);
          const uint64_t original=((uint64_t)(rb+(p*256+tid)/2)*80+
              kb+(p*256+tid)%2)*34;
          assert(got==expected && got==original && got<=LIE_SSM_Q8_BYTES-34);
          assert(got%2==0 && (uint64_t)got+18+16<=LIE_SSM_Q8_BYTES);
          ++checks;
        }
  assert(checks==1310720);
  printf("{\"GPU_used\":false,\"reached_offset_checks\":%" PRIu64
      ",\"source_bytes\":%u,\"original_64bit_oracle\":true}\n",checks,LIE_SSM_Q8_BYTES);
}
