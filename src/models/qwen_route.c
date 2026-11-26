/* SPDX-License-Identifier: MIT
 * Derived from Gufo f783fedb and LIE's retained Q2 routing preparation.
 * See third_party/gufo/qwen-route-port.json. */
#include "lie/qwen_route.h"
#include <limits.h>
#include <string.h>

void lie_qwen_route_reset(lie_qwen_route_state *s) {
    /* Match the original early-return reset: other metadata is not consumed
     * until a successful matrix-row preparation publishes it again. */
    s->max_rows = 0;
    s->tiles64 = 0;
    s->pair_tiles = 0;
    s->pair_offset = 0;
    s->pair_rows = 64;
    s->tail_tiles = 0;
    s->mixed = false;
}

size_t lie_qwen_route_capacity(size_t slots, uint32_t experts) {
    if (!experts || experts > 65536u || slots > SIZE_MAX - (size_t)experts * 15u)
        return 0;
    size_t tiles = (slots + (size_t)experts * 15u) / 16u;
    if (tiles > SIZE_MAX - experts - 1u) return 0;
    return tiles + experts + 1u;
}

uint32_t lie_qwen_route_tile_rows(size_t slots, uint32_t experts) {
    return slots >= (size_t)16 * experts ? 48u : 16u;
}

int32_t lie_qwen_route_tile_cols(const uint32_t *counts, uint32_t experts) {
    if (!counts || !experts) return 0;
    int32_t best_cols = 0;
    uint64_t best_cost = 0;
    for (uint32_t w = 16; w <= 80; w += 16) {
        uint64_t cost = 0;
        for (uint32_t e = 0; e < experts; ++e) {
            const uint32_t c = counts[e];
            if (c == 0u) continue;
            cost += ((uint64_t)c + w - 1u) / w * (w + 16u);
        }
        if (best_cols == 0 || cost < best_cost) {
            best_cols = (int32_t)w;
            best_cost = cost;
        }
    }
    return best_cols;
}

lie_qwen_route_limits lie_qwen_route_limits_make(const lie_qwen_route_state *s,
                                                 uint32_t tokens, uint32_t used,
                                                 uint32_t experts) {
    if (s->max_rows > 0)
        return (lie_qwen_route_limits){(int32_t)s->max_rows, s->tile_cols};
    uint64_t mean = (uint64_t)tokens * used / (experts ? experts : 1u);
    if (mean < 1) mean = 1;
    int32_t cols = 80;
    for (int32_t c = 16; c < 80; c += 16) {
        if ((uint32_t)c >= 2 * mean) { cols = c; break; }
    }
    return (lie_qwen_route_limits){(int32_t)tokens, cols};
}

bool lie_qwen_route_mixed_tiles(const uint32_t *counts, uint32_t experts,
                                uint32_t tokens, uint32_t used, int32_t *map,
                                size_t capacity, lie_qwen_route_spans *spans) {
    if (!counts || !map || !spans || !experts || experts > 512 || !tokens ||
        tokens > 8192 || !used || used > experts)
        return false;
    uint32_t total = 0, wide = 0, tail = 0;
    for (uint32_t e = 0; e < experts; ++e) {
        if (counts[e] > tokens) return false;
        const uint32_t groups = (counts[e] + 63u) / 64u;
        wide += groups / 2u;
        tail += groups & 1u;
        total += counts[e];
    }
    if (total != tokens * used || (size_t)wide + tail > capacity) return false;
    uint32_t wi = 0, ti = wide;
    for (uint32_t e = 0; e < experts; ++e) {
        const uint32_t groups = (counts[e] + 63u) / 64u;
        for (uint32_t j = 0; j < groups / 2u; ++j)
            map[wi++] = (int32_t)(e | (j << 16));
        if (groups & 1u)
            map[ti++] = (int32_t)(e | ((groups - 1u) << 16));
    }
    spans->wide = wide;
    spans->tail = tail;
    return true;
}

bool lie_qwen_route_prepare(const uint32_t *counts, uint32_t experts,
                            uint32_t tokens, uint32_t used, bool mixed_iq2,
                            int32_t *map, size_t capacity,
                            lie_qwen_route_state *state, size_t *upload_tiles) {
    if (!counts || !map || !state || !upload_tiles || !tokens ||
        tokens > INT32_MAX || !experts || experts > 65536u || !used || used > experts)
        return false;
    const uint64_t slots = (uint64_t)tokens * used;
    if (slots > SIZE_MAX) return false;
    const uint32_t rows = lie_qwen_route_tile_rows((size_t)slots, experts);
    const bool mixed = mixed_iq2 && tokens >= 1024 && tokens <= 8192 &&
                       experts <= 512 && rows == 48;
    const bool append = tokens >= 1024 && rows == 48;
    uint64_t down = 0, tiles64 = 0, tiles128 = 0, wide = 0, tail = 0, total = 0;
    uint32_t max_rows = 0;
    /* Validate before writing any map entry. The original encoding reserves
     * sixteen bits each for expert and tile; no admitted model exceeds these
     * limits. Invalid external geometry must not wrap a map descriptor. */
    for (uint32_t e = 0; e < experts; ++e) {
        const uint32_t c = counts[e];
        if (c > tokens || c > 16u * 65536u) return false;
        const uint32_t padded = (c + 15u) / 16u * 16u;
        down += (padded + rows - 1u) / rows;
        const uint32_t groups = (padded + 63u) / 64u;
        tiles64 += groups;
        tiles128 += (c + 127u) / 128u;
        wide += groups / 2u;
        tail += groups & 1u;
        total += c;
        if (c > max_rows) max_rows = c;
    }
    const bool use128 = append && !mixed && tiles128 * 4 <= tiles64 * 3;
    const uint64_t appended = mixed ? wide + tail : append ? tiles64 + (use128 ? tiles128 : 0) : 0;
    const uint64_t count = down + appended;
    if (count > capacity || count > UINT32_MAX ||
        (mixed && (total != slots || wide + tail > lie_qwen_route_capacity((size_t)slots, experts))))
        return false;
    lie_qwen_route_state result = *state;
    lie_qwen_route_reset(&result);
    result.max_rows = max_rows ? max_rows : 1u;
    result.down_tiles = (uint32_t)down;
    result.tile_rows = rows;
    result.tile_cols = lie_qwen_route_tile_cols(counts, experts);
    uint32_t at = 0;
    for (uint32_t e = 0; e < experts; ++e) {
        const uint32_t padded = (counts[e] + 15u) / 16u * 16u;
        for (uint32_t j = 0; j < (padded + rows - 1u) / rows; ++j)
            map[at++] = (int32_t)(e | (j << 16));
    }
    if (mixed) {
        lie_qwen_route_spans spans;
        /* All conditions were validated before the first map write. */
        (void)lie_qwen_route_mixed_tiles(counts, experts, tokens, used, map + at,
                                        capacity - at, &spans);
        result.pair_offset = at;
        result.pair_rows = 128;
        result.pair_tiles = spans.wide;
        result.tail_tiles = spans.tail;
        result.mixed = true;
        at += spans.wide + spans.tail;
    } else if (append) {
        for (uint32_t e = 0; e < experts; ++e) {
            const uint32_t padded = (counts[e] + 15u) / 16u * 16u;
            for (uint32_t j = 0; j < (padded + 63u) / 64u; ++j)
                map[at++] = (int32_t)(e | (j << 16));
        }
        result.tiles64 = at - result.down_tiles;
        result.pair_offset = result.down_tiles;
        result.pair_tiles = result.tiles64;
        if (use128) {
            result.pair_rows = 128;
            result.pair_offset = at;
            result.pair_tiles = (uint32_t)tiles128;
            for (uint32_t e = 0; e < experts; ++e)
                for (uint32_t j = 0; j < (counts[e] + 127u) / 128u; ++j)
                    map[at++] = (int32_t)(e | (j << 16));
        }
    }
    *state = result;
    *upload_tiles = at;
    return true;
}

static uint32_t tile_expert(int32_t descriptor) {
    return (uint32_t)descriptor & UINT32_C(0xffff);
}

static bool valid_mixed_span(const int32_t *tiles, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (tiles[i] < 0 || tile_expert(tiles[i]) >= 512 ||
            (i && tile_expert(tiles[i - 1]) > tile_expert(tiles[i])))
            return false;
    }
    return true;
}

bool lie_qwen_route_append_mixed_pair(int32_t *map, size_t capacity,
                                     const lie_qwen_route_state *state, size_t *upload_tiles) {
    if (!map || !state || !upload_tiles || !state->mixed || state->pair_rows != 128 ||
        state->pair_offset > *upload_tiles || *upload_tiles > capacity)
        return false;
    const size_t first = state->pair_offset;
    const size_t count = *upload_tiles - first;
    const size_t wide = state->pair_tiles, tail = state->tail_tiles;
    if (wide > count || tail != count - wide || count > capacity - *upload_tiles)
        return false;
    const int32_t *wide_map = map + first, *tail_map = wide_map + wide;
    if (!valid_mixed_span(wide_map, wide) || !valid_mixed_span(tail_map, tail))
        return false;
    int32_t *out = map + *upload_tiles;
    size_t i = 0, j = 0;
    while (i < wide || j < tail) {
        if (j == tail || (i < wide && tile_expert(wide_map[i]) <= tile_expert(tail_map[j]))) {
            const uint32_t descriptor = (uint32_t)wide_map[i++] | UINT32_C(0x80000000);
            memcpy(out++, &descriptor, sizeof descriptor);
        } else {
            *out++ = tail_map[j++];
        }
    }
    *upload_tiles += count;
    return true;
}
