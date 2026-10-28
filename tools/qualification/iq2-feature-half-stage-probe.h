/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_IQ2_FEATURE_HALF_STAGE_PROBE_H
#define LIE_QUALIFY_IQ2_FEATURE_HALF_STAGE_PROBE_H
#include "lie/hip_qwen_routed.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private entry only: the existing C17 planner owns borrowed-shape validation. */
bool lie_qualify_iq2_feature_half_stage(
    const lie_qwen_routed_request *, const lie_qwen_routed_bindings *, void *);
#ifdef __cplusplus
}
#endif
#endif
