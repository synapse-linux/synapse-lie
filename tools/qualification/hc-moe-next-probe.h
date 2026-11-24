/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_MOE_NEXT_H
#define LIE_QUALIFY_HC_MOE_NEXT_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "lie/qwen_hc_moe_next.h"
typedef lie_qwen_hc_moe_next_buffer lie_hmn_buffer;
typedef lie_qwen_hc_moe_next_binding lie_hmn_binding;
#define lie_hmn_plan lie_qwen_hc_moe_next_plan
#define LIE_HMN_RES LIE_QWEN_HMN_RES
#define LIE_HMN_EXPERT LIE_QWEN_HMN_EXPERT
#define LIE_HMN_WEIGHTS LIE_QWEN_HMN_WEIGHTS
#define LIE_HMN_SHARED LIE_QWEN_HMN_SHARED
#define LIE_HMN_GATE LIE_QWEN_HMN_GATE
#define LIE_HMN_INJECT LIE_QWEN_HMN_INJECT
#define LIE_HMN_GAMMA LIE_QWEN_HMN_GAMMA
#define LIE_HMN_SCALES LIE_QWEN_HMN_SCALES
#define LIE_HMN_HALF LIE_QWEN_HMN_HALF
#define LIE_HMN_NEXT_W LIE_QWEN_HMN_NEXT_W
#define LIE_HMN_NEXT LIE_QWEN_HMN_NEXT
#define LIE_HMN_BUFFERS LIE_QWEN_HMN_BUFFERS
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_moe_next(const lie_hmn_binding *, bool fused, void *stream);
#ifdef __cplusplus
}
#endif
#endif
