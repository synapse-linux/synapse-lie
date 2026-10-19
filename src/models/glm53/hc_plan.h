/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_HC_PLAN_H
#define LIE_GLM53_HC_PLAN_H
#include "lie/glm53.h"
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GLM53_HC_REGULAR,
    GLM53_HC_FUSED_DECODE,
    GLM53_HC_SPLIT_COLLAPSE_DECODE,
    GLM53_HC_FUSED_PREFILL
} lie_glm53_hc_mode;
typedef struct {
    bool decode, ffn;
    uint32_t tokens;
    bool fused_decode, split_collapse_decode;
    bool fused_prefill, apply_fused_prefill;
} lie_glm53_hc_request;
typedef struct {
    lie_glm53_hc_mode mode;
    lie_glm53_role fn, scale, base, norm;
    bool apply_fused_prefill;
} lie_glm53_hc_plan;

/* Pure C17 host selection. Numerical operations and buffer lifetimes stay in
 * the session; fused decode has priority over split/collapse decode. */
lie_glm53_hc_plan lie_glm53_hc_plan_make(lie_glm53_hc_request request);
#ifdef __cplusplus
}
#endif
#endif
