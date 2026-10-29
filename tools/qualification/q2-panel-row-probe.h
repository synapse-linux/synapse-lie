/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q2_PANEL_ROW_PROBE_H
#define LIE_QUALIFY_Q2_PANEL_ROW_PROBE_H
#include "q2-panel-native-decode-probe.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Same exact borrowed source/shape/14-kernarg contract, no allocation or retry. */
bool lie_qualify_q2_panel_row_decode(const lie_qwen_moe_vector_shape *,
    const void *,size_t,const void *,const int32_t *,float *,void *);
#ifdef __cplusplus
}
#endif
#endif
