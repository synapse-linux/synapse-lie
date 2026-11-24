/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_DEVICE_H
#define LIE_DEEPSEEK41_DEVICE_H
#include "lie/gpu_launch.h"
#include <stddef.h>

#define LIE_DEEPSEEK41_PHYSICAL_CONTEXT 1048576u
#define LIE_DEEPSEEK41_CANDIDATE_BLOCK 8u
#define LIE_DEEPSEEK41_INDEX_HEADS 32u
#define LIE_DEEPSEEK41_INDEX_WIDTH 128u

typedef struct { void *data; size_t bytes; } lie_deepseek41_device_span;
#endif
