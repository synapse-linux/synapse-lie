/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MTP_COSTS_INTERNAL_H
#define LIE_QWEN_MTP_COSTS_INTERNAL_H
#include <stdint.h>
#include "lie/qwen_mtp_policy.h"
/* Shared pinned cost curve for physical-batch and per-session controllers. */
void lie_qwen_mtp_cycle_costs(uint32_t context,uint32_t concurrency,float out[8]);
void lie_qwen_mtp_cycle_costs_for(lie_qwen_mtp_policy,uint32_t context,
    uint32_t concurrency,float out[8]);
#endif
