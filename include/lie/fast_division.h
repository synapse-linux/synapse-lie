/* SPDX-License-Identifier: MIT
 * Original constant-division metadata from the pinned Gufo/ggml HIP port.
 * This is host metadata preparation, not model numerical execution. */
#ifndef LIE_FAST_DIVISION_H
#define LIE_FAST_DIVISION_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    uint32_t multiplier, shift, divisor;
} lie_fast_division_values;
/* Preserve the original multiplier/shift calculation, including shift32 for
 * large divisors. This does not qualify device division for every uint32_t
 * input. The reached kernel callers retain their original shape admission.
 * Refusal leaves *out unchanged. No allocation, device access or global state. */
static inline bool lie_fast_division_make(uint64_t divisor,
                                         lie_fast_division_values *out) {
    if (!out || !divisor || divisor > UINT32_MAX) return false;
    const uint32_t d = (uint32_t)divisor;
    uint32_t shift = 0;
    while (shift < 32 && (UINT32_C(1) << shift) < d) ++shift;
    const uint32_t multiplier = (uint32_t)(
        (UINT64_C(1) << 32) * ((UINT64_C(1) << shift) - d) / d + 1);
    const lie_fast_division_values values = {multiplier, shift, d};
    *out = values;
    return true;
}
#ifdef __cplusplus
}
#endif
#endif
