/* SPDX-License-Identifier: MIT */
#include "qwen-route-capture.h"
#include <stdio.h>

bool __real_lie_qwen_route_prepare(const uint32_t *, uint32_t, uint32_t,
    uint32_t, bool, int32_t *, size_t, lie_qwen_route_state *, size_t *);

/* Linker wrapping observes the existing host boundary after exactly one call
 * of the original encoder. This single-executor diagnostic has no production
 * concurrency contract. The normal executable and its archives are untouched. */
bool __wrap_lie_qwen_route_prepare(const uint32_t *counts, uint32_t experts,
    uint32_t tokens, uint32_t used, bool mixed, int32_t *map, size_t capacity,
    lie_qwen_route_state *state, size_t *tiles) {
    bool ok = __real_lie_qwen_route_prepare(counts, experts, tokens, used,
                                           mixed, map, capacity, state, tiles);
    if (!ok || experts != 512 || tokens != 2048 || used != 10 || !mixed)
        return ok;
    static uint32_t sequence;
    char data[LIE_ROUTE_CAPTURE_BYTES];
    size_t bytes = lie_route_capture_format(data, sizeof(data), ++sequence,
                                            counts, map, *tiles, state);
    if (!bytes || fputs("LIE_QWEN_ROUTE_CAPTURE ", stderr) == EOF ||
        fwrite(data, 1, bytes, stderr) != bytes) {
        fputs("LIE_QWEN_ROUTE_CAPTURE_ERROR\n", stderr);
        return false;
    }
    return true;
}
