/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_VISION_INPUT_H
#define LIE_HIP_QWEN_VISION_INPUT_H
#include "lie/qwen_vision_input.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_hip_qwen_vision_input_open(uint32_t device,void *stream,
    lie_qwen_vision_input **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
