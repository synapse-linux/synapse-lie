/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_DEVICE_INTERNAL_H
#define LIE_DEEPSEEK41_DEVICE_INTERNAL_H
#include "lie/deepseek41_device.h"

/* Bounds all arithmetic before checking overlap. Unused spans have a
 * required length of zero and are omitted from the later alias checks.
 * Alignment may be NULL when another binding already checked it. */
static inline bool lie_deepseek41_spans_valid(const lie_deepseek41_device_span *spans,
    const size_t *required, const size_t *alignment, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!required[i])
            continue;
        const uintptr_t start = (uintptr_t)spans[i].data;
        if (!start || spans[i].bytes < required[i] || (alignment && start % alignment[i]) ||
            start > UINTPTR_MAX - required[i])
            return false;
        for (size_t j = 0; j < i; ++j) {
            const uintptr_t before = (uintptr_t)spans[j].data;
            if (required[j] && start < before + required[j] && before < start + required[i])
                return false;
        }
    }
    return true;
}
#endif
