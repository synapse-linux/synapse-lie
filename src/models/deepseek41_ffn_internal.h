/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_FFN_INTERNAL_H
#define LIE_DEEPSEEK41_FFN_INTERNAL_H
#include "lie/deepseek41_ffn.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Consumes the exact grid and spans checked by lie_deepseek41_ffn_bind. */
bool lie_hip_deepseek41_ffn_swiglu(lie_gpu_launch_grid grid, uint32_t rows,
    const lie_deepseek41_ffn_buffers *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
