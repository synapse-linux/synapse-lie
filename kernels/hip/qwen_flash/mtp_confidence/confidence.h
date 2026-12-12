/* SPDX-License-Identifier: MIT */
#ifndef LIE_G01_MTP_CONFIDENCE_H
#define LIE_G01_MTP_CONFIDENCE_H
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif
/* Diagnostic only. Inputs and four result words are borrowed until stream
 * retirement. The caller remaps word 0 using the original device routine.
 * Words 1..3 retain probability bits, the local winner and a map check. */
bool lie_g01_draft_confidence(const float *logits, const int32_t *winner,
    uint32_t rows, const int32_t *table, uint32_t *result, void *stream);
#ifdef __cplusplus
}
#endif
#endif
