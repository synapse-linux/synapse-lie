/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_OUTPUT_ORIGIN_H
#define LIE_QUALIFICATION_OUTPUT_ORIGIN_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
/* Private fixture allocation view only. Keep the original prefix, complete
 * logical payload and suffix inside the owned allocation; align the payload
 * without modifying any host generator, kernel argument extent or oracle. */
typedef struct lie_output_origin {
    uintptr_t start;
    uintptr_t payload;
    uintptr_t end;
    size_t allocation_bytes;
    size_t bias;
} lie_output_origin;
static inline bool lie_output_origin_plan(uintptr_t base, size_t span,
    size_t prefix, lie_output_origin *out) {
    if (!out || !base || !span || prefix > span || span > SIZE_MAX - 255 ||
        base > UINTPTR_MAX - (span + 255))
        return false;
    const size_t bias = (256 - ((base + prefix) & 255)) & 255;
    const lie_output_origin view = {base + bias, base + bias + prefix,
        base + bias + span, span + 255, bias};
    *out = view;
    return true;
}
#endif
