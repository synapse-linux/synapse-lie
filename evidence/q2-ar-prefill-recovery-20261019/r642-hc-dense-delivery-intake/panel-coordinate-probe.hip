// SPDX-License-Identifier: MIT
// Device compilation control only; this kernel is never launched.
#include <hip/hip_runtime.h>
#include "hc_up_panel_layout.h"
extern "C" __global__ void lie_probe_hc_panel_coordinates(unsigned* output,
                                                        unsigned row,
                                                        unsigned k) {
  unsigned native = 0, packed = 0;
  const unsigned live = (unsigned)lie_hc_up_panel_coordinate(
      row + threadIdx.x, k, &native, &packed);
  output[3u * threadIdx.x] = live;
  output[3u * threadIdx.x + 1u] = native;
  output[3u * threadIdx.x + 2u] = packed;
}
