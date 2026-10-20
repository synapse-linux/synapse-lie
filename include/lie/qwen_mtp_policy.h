/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MTP_POLICY_H
#define LIE_QWEN_MTP_POLICY_H

/* Immutable executor policy, not serialized estimator history. The model's
 * numerical identity binds this profile and prevents cross-profile reuse. */
typedef enum {
    LIE_QWEN_MTP_POLICY_LEGACY = 0,
    LIE_QWEN_MTP_POLICY_CACHED_VECTOR = 1
} lie_qwen_mtp_policy;

#endif
