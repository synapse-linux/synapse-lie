/* SPDX-License-Identifier: MIT */
#include "output-q8-address.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>

int main(void) {
  uint64_t checks = 0;
  for (uint32_t rb = 0; rb < 2560; rb += 256)
    for (uint32_t tid = 0; tid < 256; ++tid)
      for (uint32_t p = 0; p < 2; ++p)
        for (uint32_t kb = 0; kb < 192; kb += 2) {
          uint32_t checked = UINT32_MAX;
          assert(lie_output_q8_checked_offset(rb, tid, p, kb, &checked));
          const uint32_t got = lie_output_q8_stage_offset(
              lie_output_q8_row_offset(rb, tid, p), kb, tid);
          const uint64_t original = ((uint64_t)(rb + (p * 256 + tid) / 2) *
              (6144 / 32) + kb + (p * 256 + tid) % 2) * 34;
          assert(got == checked && got == original && got % 2 == 0);
          assert((uint64_t)got + 2 + 16 <= LIE_OUTPUT_Q8_BYTES);
          assert((uint64_t)got + 18 + 16 <= LIE_OUTPUT_Q8_BYTES);
          ++checks;
        }
  assert(checks == UINT64_C(491520));
  uint32_t out = 0xa5a5a5a5u;
#define REFUSE(rb, tid, part, kb) \
  assert(!lie_output_q8_checked_offset(rb, tid, part, kb, &out) && out == 0xa5a5a5a5u)
  REFUSE(1, 0, 0, 0); REFUSE(2560, 0, 0, 0); REFUSE(UINT32_MAX, 0, 0, 0);
  REFUSE(0, 256, 0, 0); REFUSE(0, UINT32_MAX, 0, 0);
  REFUSE(0, 0, 2, 0); REFUSE(0, 0, UINT32_MAX, 0);
  REFUSE(0, 0, 0, 1); REFUSE(0, 0, 0, 192); REFUSE(0, 0, 0, UINT32_MAX);
#undef REFUSE
  assert(!lie_output_q8_checked_offset(0, 0, 0, 0, NULL));
  printf("{\"GPU_used\":false,\"reached_offset_checks\":%" PRIu64
         ",\"source_bytes\":%u,\"original_64bit_oracle\":true,\"refusals\":11}\n",
         checks, LIE_OUTPUT_Q8_BYTES);
}
