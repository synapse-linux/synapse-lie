/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_HC_POLICY_H
#define LIE_CUDA_QWEN4EXP_HC_POLICY_H
#include "lie/cuda_qmm.h"
/* Variant 2 retains the all-phase diagnostic. Variant 1 is decode-only,
 * including cohort rows; a short prefill tail must retain its prefill path. */
static inline int lie_cuda_qwen4exp_hc_policy_selected(
    unsigned variant, unsigned rows, lie_cuda_qmm_mode mode) {
    if(!rows || (mode!=LIE_CUDA_QMM_DECODE&&mode!=LIE_CUDA_QMM_PREFILL))return 0;
    return variant==2u || (variant==1u&&mode==LIE_CUDA_QMM_DECODE&&rows<=8u);
}
#endif
