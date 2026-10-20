/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_MTP_VOCAB_H
#define LIE_HIP_MTP_VOCAB_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Asynchronous leaves; arrays/stream are borrowed until device retirement.
 * Table entries are valid physical IDs or -1. Remapped IDs come from the
 * bounded prefix+table logits. Gather reads every source before overwriting. */
bool lie_hip_mtp_vocab_mask(float *, const int32_t *, uint32_t slots, void *stream);
bool lie_hip_mtp_vocab_gather(float *, const int32_t *, uint32_t prefix,
    uint32_t slots, void *stream);
bool lie_hip_mtp_vocab_remap(uint32_t *, uint32_t count, uint32_t prefix,
    const int32_t *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
