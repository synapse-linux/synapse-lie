// SPDX-License-Identifier: MIT
// Qualification-only integer retiling of existing compact GPU bounds.
#include <hip/hip_runtime.h>
#include "q2-tile32-device-map.h"
namespace {
__global__ __launch_bounds__(32) void Q2Tile32MapKernel(
        const int32_t *__restrict__ bounds, int32_t *__restrict__ tiles,
        uint32_t *__restrict__ count, uint32_t expected) {
    const unsigned lane = threadIdx.x;
    unsigned sizes[16], subtotal = 0;
    bool valid = bounds[0] == 0 && unsigned(bounds[512]) <= LIE_Q2_T32_MAX_ROWS;
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned e = lane * 16 + i;
        const unsigned begin = unsigned(bounds[e]), end = unsigned(bounds[e + 1]);
        const bool good = begin <= end && end <= LIE_Q2_T32_MAX_ROWS &&
                          end - begin <= 2048 && (end - begin) % 16 == 0;
        valid = valid && good;
        sizes[i] = good ? (end - begin + 31) / 32 : 0;
        subtotal += sizes[i];
    }
    unsigned prefix = subtotal;
#pragma unroll
    for (unsigned delta = 1; delta < 32; delta <<= 1) {
        const unsigned previous = __shfl_up(prefix, delta, 32);
        if (lane >= delta) prefix += previous;
    }
    const unsigned total = __shfl(prefix, 31, 32);
    if (unsigned(__ballot(valid)) != UINT32_MAX || total != expected) {
        if (lane == 0) *count = UINT32_MAX;
        return;
    }
    unsigned at = prefix - subtotal;
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned e = lane * 16 + i;
        for (unsigned tile = 0; tile < sizes[i]; ++tile)
            tiles[at++] = int32_t(e | (tile << 16));
    }
    if (lane == 31) *count = total;
}
}
extern "C" bool lie_qualify_q2_tile32_map_gpu(const int32_t *bounds,
        int32_t *tiles, uint32_t *count, uint32_t expected, void *opaque) {
    if (!lie_q2_tile32_device_map_valid(bounds, tiles, count, expected)) return false;
    hipLaunchKernelGGL(Q2Tile32MapKernel, dim3(1), dim3(32), 0,
        static_cast<hipStream_t>(opaque), bounds, tiles, count, expected);
    return hipGetLastError() == hipSuccess;
}
