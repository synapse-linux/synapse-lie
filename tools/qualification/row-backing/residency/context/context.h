// SPDX-License-Identifier: MIT
#ifndef G01_CONTEXT_H
#define G01_CONTEXT_H
#include "lie/gpu_resources.h"
#ifdef __cplusplus
extern "C" {
#endif

enum {
    G01_CAPACITY = 262273,
    G01_FIRST_ROWS = 16384,
    G01_GUARD = 2 * 2048,
    G01_LIMIT = G01_FIRST_ROWS - G01_GUARD,
    G01_SEGMENTS = (G01_CAPACITY + G01_GUARD + G01_FIRST_ROWS - 1) / G01_FIRST_ROWS,
    G01_KV = 1024,
    G01_INDEX = 512
};
/* A full logical charge precedes every reservation. Keep a contiguous
 * zeroed prefix and extend by whole segments before crossing the guard. */
lie_status g01_context_take(lie_gpu_resources *, size_t row_bytes, size_t bytes,
                            void **out, lie_error *);
lie_status g01_context_cover(lie_gpu_resources *, size_t end, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
