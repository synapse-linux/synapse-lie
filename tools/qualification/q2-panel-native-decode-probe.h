/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q2_PANEL_NATIVE_DECODE_PROBE_H
#define LIE_QUALIFY_Q2_PANEL_NATIVE_DECODE_PROBE_H
#include "lie/qwen_moe_vector.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private ordinary ten-slot target row only. Same original Rows4 kernel ABI;
 * no allocation, packing, state mutation, model selection or native retry. */
bool lie_qualify_q2_panel_rowmajor_decode(const lie_qwen_moe_vector_shape *,
    const void *,size_t,const void *,const int32_t *,float *,void *);
bool lie_qualify_q2_panel_native_decode(const lie_qwen_moe_vector_shape *,
    const void *,size_t,const void *,const int32_t *,float *,void *);
#ifdef __cplusplus
}
#endif
#endif
