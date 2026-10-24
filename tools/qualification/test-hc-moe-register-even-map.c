/* SPDX-License-Identifier: MIT */
/* CPU permutation/lifetime fixture, not model or GPU numerical evidence. */
#include "../../kernels/hip/qwen_flash/hc_moe_register_even_map.h"
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

enum { H = 2560, D = 10240, T = 256, C = 10, ODD = 5120 };

static bool verify(unsigned stream2_chunk_delta, unsigned *tail_lanes) {
  unsigned regs[T][C][4], lds[ODD], stores[ODD], consumed[D];
  memset(regs, 0, sizeof(regs));
  memset(lds, 0, sizeof(lds));
  memset(stores, 0, sizeof(stores));
  memset(consumed, 0, sizeof(consumed));
  /* Producer ownership is the selected native flattened row. */
  for (unsigned thread = 0; thread < T; ++thread)
    for (unsigned chunk = 0; chunk < C; ++chunk)
      for (unsigned component = 0; component < 4; ++component) {
        const unsigned e = (chunk * T + thread) * 4 + component;
        const unsigned stream = e / H, dimension = e % H;
        regs[thread][chunk][component] = e + 1;
        if (stream & 1u) {
          const unsigned at = lie_hmn_odd_offset(stream, dimension);
          if (at >= ODD || stores[at]++) return false;
          lds[at] = e + 1;
        }
      }
  for (unsigned i = 0; i < ODD; ++i)
    if (stores[i] != 1 || lds[i] == 0) return false;
  *tail_lanes = 0;
  /* Consumer coordinates come independently from the three injection CTAs. */
  for (unsigned part = 0; part < 3; ++part)
    for (unsigned thread = 0; thread < T; ++thread) {
      const unsigned dimension = (part * T + thread) * 4;
      if (dimension >= H) { ++*tail_lanes; continue; }
      for (unsigned stream = 0; stream < 4; ++stream)
        for (unsigned component = 0; component < 4; ++component) {
          const unsigned e = stream * H + dimension + component;
          unsigned actual;
          if (stream & 1u) {
            const unsigned at = lie_hmn_odd_offset(stream, dimension + component);
            if (at >= ODD) return false;
            actual = lds[at];
          } else {
            unsigned chunk = lie_hmn_even_chunk(stream, part);
            if (stream == 2 && stream2_chunk_delta != 5)
              chunk = part + stream2_chunk_delta;
            if (chunk >= C) return false;
            actual = regs[thread][chunk][component];
          }
          if (actual != e + 1 || consumed[e]++) return false;
        }
    }
  for (unsigned i = 0; i < D; ++i)
    if (consumed[i] != 1) return false;
  return true;
}

int main(void) {
  unsigned tail = 0;
  assert(lie_hmn_even_chunk(0, 0) == 0);
  assert(lie_hmn_even_chunk(2, 0) == 5);
  assert(verify(5, &tail));
  assert(tail == 128);
  unsigned refused = 0;
  for (unsigned delta = 0; delta <= 10; ++delta)
    if (delta != 5) {
      assert(!verify(delta, &tail));
      ++refused;
    }
  printf("{\"passed\":true,\"scalar_coordinates\":10240,"
         "\"unique_odd_stores\":5120,\"tail_threads\":128,"
         "\"incorrect_chunk_maps_refused\":%u,\"GPU_used\":false}\n", refused);
  return 0;
}
