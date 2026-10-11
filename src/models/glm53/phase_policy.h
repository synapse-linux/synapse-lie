/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_PHASE_POLICY_H
#define LIE_GLM53_PHASE_POLICY_H

/* A shared kernel family may be enabled for either inference phase without
 * forcing it onto the other phase. */
static inline int lie_glm53_feature_for_phase(
    int decode_phase, int prefill_enabled, int decode_enabled) {
    return decode_phase ? !!decode_enabled : !!prefill_enabled;
}

#endif
