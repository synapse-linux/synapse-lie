/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_OUTPUT_Q8_ADDRESS_PROBE_H
#define LIE_QUALIFICATION_OUTPUT_Q8_ADDRESS_PROBE_H
#include "output-q8-address.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_output_q8_native64(const void *, const void *, float *,
    uint32_t, uint32_t, uint32_t, void *);
bool lie_qualify_output_q8_buffer32(const void *, const void *, float *,
    uint32_t, uint32_t, uint32_t, void *);
#ifdef __cplusplus
}
#endif
#endif
