/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_IQ2_FEATURE_HEADER_REUSE_PROBE_H
#define LIE_QUALIFY_IQ2_FEATURE_HEADER_REUSE_PROBE_H
#include "lie/hip_qwen_routed.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Qualification only; original C17 borrowed-buffer/shape policy is retained. */
bool lie_qualify_iq2_feature_header_reuse(
    const lie_qwen_routed_request *, const lie_qwen_routed_bindings *, void *);
#ifdef __cplusplus
}
#endif
#endif
