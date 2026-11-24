/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_CU_MODE_PROBE_H
#define LIE_QUALIFY_Q8_CU_MODE_PROBE_H
#include "q8-compact-scales-binding.h"
#ifdef __cplusplus
extern "C" {
#endif
int lie_qualify_q8_cu_mode(const lie_q8_compact_scales_binding *,
    const lie_qwen_dense_request *,void *);
#ifdef __cplusplus
}
#endif
#endif
