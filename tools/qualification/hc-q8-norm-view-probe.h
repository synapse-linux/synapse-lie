/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_Q8_NORM_VIEW_H
#define LIE_QUALIFY_HC_Q8_NORM_VIEW_H
#include "lie/qwen_hc.h"
#include "lie/qwen_stage.h"
#include "lie/qwen_hc_q8_norm_view.h"
typedef lie_qwen_hqv_span lie_hqv_span;
typedef lie_qwen_hqv_binding lie_hqv_binding;
#define lie_hqv_valid lie_qwen_hqv_valid
#define LIE_HQV_RES LIE_QWEN_HQV_RES
#define LIE_HQV_BLOCK LIE_QWEN_HQV_BLOCK
#define LIE_HQV_INJECT LIE_QWEN_HQV_INJECT
#define LIE_HQV_GAMMA LIE_QWEN_HQV_GAMMA
#define LIE_HQV_NEXT_W LIE_QWEN_HQV_NEXT_W
#define LIE_HQV_NORMAL LIE_QWEN_HQV_NORMAL
#define LIE_HQV_NORM_HALF LIE_QWEN_HQV_NORM_HALF
#define LIE_HQV_SCALES LIE_QWEN_HQV_SCALES
#define LIE_HQV_NEXT LIE_QWEN_HQV_NEXT
#define LIE_HQV_DOWN_W LIE_QWEN_HQV_DOWN_W
#define LIE_HQV_UP_W LIE_QWEN_HQV_UP_W
#define LIE_HQV_LOW LIE_QWEN_HQV_LOW
#define LIE_HQV_LOW_HALF LIE_QWEN_HQV_LOW_HALF
#define LIE_HQV_MIX LIE_QWEN_HQV_MIX
#define LIE_HQV_MIX_HALF LIE_QWEN_HQV_MIX_HALF
#define LIE_HQV_Q8 LIE_QWEN_HQV_Q8
#define LIE_HQV_COUNT LIE_QWEN_HQV_COUNT
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_q8_norm_view(const lie_hqv_binding *, bool candidate, void *stream);
/* Actual kernel identities for the synthetic graph binding gate only. */
void *lie_qualify_hc_q8_norm_view_function(bool candidate, unsigned stage);
#ifdef __cplusplus
}
#endif
#endif
