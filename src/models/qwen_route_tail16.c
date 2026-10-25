/* SPDX-License-Identifier: MIT */
#include "lie/qwen_route_tail16.h"
#include <limits.h>
#include <string.h>

typedef struct { uintptr_t first, end; } host_span;

static bool span_make(const void *p, size_t count, size_t width,
                      size_t alignment, host_span *out) {
    const uintptr_t first = (uintptr_t)p;
    if (!p || !count || first % alignment || count > SIZE_MAX / width)
        return false;
    const size_t bytes = count * width;
    if (bytes > UINTPTR_MAX - first) return false;
    *out = (host_span){first, first + bytes};
    return true;
}

static uint32_t padded_rows(uint32_t count) {
    return (count + 15u) / 16u * 16u;
}

static bool tail16(uint32_t padded, uint32_t tile) {
    return padded - tile * 48u == 16u && tile * 3u <= INT16_MAX;
}

bool lie_qwen_route_tail16_prepare(const lie_qwen_route_tail16_request *request,
                                  const uint32_t *counts, size_t experts,
                                  const int32_t *source, size_t map_tiles,
                                  int32_t *destination, size_t capacity,
                                  lie_qwen_route_tail16_plan *out) {
    host_span spans[5];
    if (!experts || experts > 65536u || !map_tiles ||
        map_tiles > UINT32_MAX || capacity < map_tiles ||
        !span_make(request, 1, sizeof(*request), _Alignof(lie_qwen_route_tail16_request), &spans[0]) ||
        !span_make(counts, experts, sizeof(*counts), _Alignof(uint32_t), &spans[1]) ||
        !span_make(source, map_tiles, sizeof(*source), _Alignof(int32_t), &spans[2]) ||
        !span_make(destination, capacity, sizeof(*destination), _Alignof(int32_t), &spans[3]) ||
        !span_make(out, 1, sizeof(*out), _Alignof(lie_qwen_route_tail16_plan), &spans[4]))
        return false;
    for (size_t i = 0; i < 5; ++i)
        for (size_t j = i + 1; j < 5; ++j)
            if (spans[i].first < spans[j].end && spans[j].first < spans[i].end)
                return false;
    if (!request->tokens || request->tokens > INT32_MAX || !request->used ||
        request->used > experts || request->tile_rows != 48u ||
        !request->down_tiles || request->down_tiles > map_tiles)
        return false;
    const uint64_t slots = (uint64_t)request->tokens * request->used;
    if (slots > SIZE_MAX) return false;
    uint64_t total = 0, down = 0;
    uint32_t narrow = 0, fallback = 0;
    for (size_t e = 0; e < experts; ++e) {
        const uint32_t c = counts[e];
        if (c > request->tokens || c > 16u * 65536u) return false;
        const uint32_t padded = padded_rows(c);
        const uint32_t tiles = (padded + 47u) / 48u;
        total += c;
        down += tiles;
        if (padded % 48u == 16u) {
            if ((tiles - 1u) * 3u <= INT16_MAX) ++narrow;
            else ++fallback;
        }
    }
    if (total != slots || down != request->down_tiles) return false;
    size_t at = 0;
    for (size_t e = 0; e < experts; ++e) {
        const uint32_t tiles = (padded_rows(counts[e]) + 47u) / 48u;
        for (uint32_t j = 0; j < tiles; ++j)
            if (source[at++] != (int32_t)((uint32_t)e | (j << 16)))
                return false;
    }

    /* Every possible refusal precedes the first write. Source/destination are
     * disjoint, so neither partition can overwrite an unread descriptor. */
    const uint32_t native = request->down_tiles - narrow;
    uint32_t ni = 0, ti = native;
    for (size_t e = 0; e < experts; ++e) {
        const uint32_t padded = padded_rows(counts[e]);
        const uint32_t tiles = (padded + 47u) / 48u;
        for (uint32_t j = 0; j < tiles; ++j) {
            if (tail16(padded, j))
                destination[ti++] = (int32_t)((uint32_t)e | ((j * 3u) << 16));
            else
                destination[ni++] = (int32_t)((uint32_t)e | (j << 16));
        }
    }
    memcpy(destination + request->down_tiles, source + request->down_tiles,
           (map_tiles - request->down_tiles) * sizeof(*source));
    lie_qwen_route_tail16_plan result = {0};
    result.native_tiles = native;
    result.tail_tiles = narrow;
    result.tail_offset = native;
    result.signed_index_fallback_tiles = fallback;
    result.map_tiles = map_tiles;
    *out = result;
    return true;
}
