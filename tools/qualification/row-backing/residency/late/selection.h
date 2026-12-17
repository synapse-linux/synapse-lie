/* SPDX-License-Identifier: MIT */
#ifndef G01_Q4_LATE_SELECTION_H
#define G01_Q4_LATE_SELECTION_H

#include <stddef.h>
#include <stdbool.h>

/* The caller retains every type, layout and consumer guard. Only the
 * isolated 20K walk may borrow a late AR binding for a shared prompt. */
static inline bool g01_late_prompt(bool c1_text, bool share, size_t capacity,
                                   size_t start, size_t count) {
    return c1_text && share && capacity == 262273 && count == 2048 &&
           start >= 8192 && start < 20480 && start % 2048 == 0;
}
#endif
