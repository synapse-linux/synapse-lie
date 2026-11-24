/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_AR_WEIGHT_RAW_PROBE_H
#define LIE_QUALIFY_Q8_AR_WEIGHT_RAW_PROBE_H
#include "q8-compact-scales-binding.h"
#define LIE_Q8_AR_RAW_ROWS 1025u
#define LIE_Q8_AR_RAW_PACKETS (LIE_Q8_AR_RAW_ROWS*64u*5u)
typedef struct {
    uint32_t offset,scale_bits,codes0,codes1;
} lie_q8_ar_raw_packet;
#ifdef __cplusplus
extern "C" {
#endif
int lie_qualify_q8_ar_weight_raw(const lie_q8_compact_scales_binding *,
    const lie_qwen_dense_request *,size_t,void *);
#ifdef __cplusplus
}
#endif
#endif
