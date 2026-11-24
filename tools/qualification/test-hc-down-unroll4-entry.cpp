// SPDX-License-Identifier: MIT
// Execute the same actual enqueue body used by the HIP probe, with a recorder
// instead of HIP. Source aliasing avoids a second lifetime/span implementation.
#include "hc-down-unroll4-probe.h"
#define lie_qualify_hc_down_buffer lie_qualify_hc_down_unroll4
#define HcDownBufferKernel HcDownUnroll4Kernel
#include "test-hc-down-buffer-entry.cpp"
