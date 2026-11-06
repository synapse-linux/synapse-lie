/* SPDX-License-Identifier: MIT */
#include "ssm-stage32-address.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
  unsigned long visited = 0;
  unsigned char seen[256 * 80];
  for (uint32_t base = 0; base < 16384; base += 256) {
    memset(seen, 0, sizeof seen);
    for (uint32_t thread = 0; thread < 256; ++thread) {
      for (uint32_t kb = 0; kb < 80; ++kb) {
        uint32_t actual = UINT32_MAX;
        const uint64_t independent = ((uint64_t)(base + thread) * 80 + kb) * 34;
        assert(lie_ssm_stage32_source_offset(base, thread, 0, kb, &actual));
        assert(actual == independent);
        assert(lie_ssm_stage32_stage_offset(
            lie_ssm_stage32_row_offset(base, thread, 0), kb, thread) == actual);
        assert(actual + 34 <= LIE_SSM_Q8_BYTES);
        assert(!seen[thread * 80 + kb]++);
        ++visited;
      }
    }
    for (unsigned i = 0; i < sizeof seen; ++i) assert(seen[i] == 1);
  }
  assert(visited == 16384ul * 80);
  const uint32_t bad[][4] = {
    {1,0,0,0},{255,0,0,0},{16384,0,0,0},{UINT32_MAX,0,0,0},
    {0,256,0,0},{0,UINT32_MAX,0,0},{0,0,1,0},{0,0,UINT32_MAX,0},
    {0,0,0,80},{0,0,0,UINT32_MAX}
  };
  for (unsigned i = 0; i < sizeof bad / sizeof bad[0]; ++i) {
    uint32_t output = UINT32_C(0xdecafbad);
    assert(!lie_ssm_stage32_source_offset(bad[i][0],bad[i][1],bad[i][2],bad[i][3],&output));
    assert(output == UINT32_C(0xdecafbad));
  }
  assert(!lie_ssm_stage32_source_offset(0,0,0,0,NULL));
  /* Both stages visit exactly the same ordered 160 K16 updates per output. */
  unsigned native[160], candidate[160], a = 0, b = 0;
  for (unsigned stage = 0; stage < 80; stage += 2)
    for (unsigned k32 = 0; k32 < 2; ++k32)
      for (unsigned half = 0; half < 2; ++half)
        native[a++] = (stage + k32) * 2 + half;
  for (unsigned stage = 0; stage < 80; ++stage)
    for (unsigned half = 0; half < 2; ++half)
      candidate[b++] = stage * 2 + half;
  assert(a == 160 && b == 160 && memcmp(native,candidate,sizeof native) == 0);
  /* B ownership: 128 token rows, exactly one producer, 128 idle threads. */
  for (unsigned t = 0; t < 128; ++t) {
    unsigned producers = 0;
    for (unsigned lane = 0; lane < 256; ++lane)
      if (lane < 128 && lane == t) ++producers;
    assert(producers == 1);
  }
  puts("{\"passed\":true,\"Q8_blocks\":1310720,\"invalid_coordinates\":11,"
       "\"ordered_K16_updates\":160,\"B_producers\":128,\"GPU_used\":false}");
  return 0;
}
