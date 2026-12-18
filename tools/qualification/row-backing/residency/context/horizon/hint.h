// SPDX-License-Identifier: MIT
#ifndef G01_CONTEXT_HINT_H
#define G01_CONTEXT_HINT_H
#include "context.h"

// Only the sized C1 experiment. All allocation and admission still use the
// full model context. Include the speculative verifier's high-water margin.
static inline size_t initial_rows(size_t prompt, size_t output) {
    if (!prompt || prompt >= G01_CAPACITY || !output || output > G01_CAPACITY-prompt)
        return 0;
    return prompt+output+8 > G01_LIMIT ? 2*G01_FIRST_ROWS : G01_FIRST_ROWS;
}

size_t g01_acquiring_rows(void);
#endif
