/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_IQ2_FEATURE_WAVE_OUTPUT_PROBE_H
#define LIE_QUALIFY_IQ2_FEATURE_WAVE_OUTPUT_PROBE_H
#include "lie/hip_qwen_routed.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private BN128 numerical probe. The existing shared C17 planner validates
 * borrowed bindings; this entry is not a model selector or normal fallback. */
bool lie_qualify_iq2_feature_wave_output(
    const lie_qwen_routed_request *, const lie_qwen_routed_bindings *, void *);
#ifdef __cplusplus
}
#endif
#endif
