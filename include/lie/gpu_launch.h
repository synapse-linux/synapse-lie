/* SPDX-License-Identifier: MIT */
#ifndef LIE_GPU_LAUNCH_H
#define LIE_GPU_LAUNCH_H
#include <stdint.h>
#include <stdbool.h>
/* Device-free value geometry; a zero grid is never a valid submission. */
typedef struct {
    uint32_t x, y, z, threads;
} lie_gpu_launch_grid;
#endif
