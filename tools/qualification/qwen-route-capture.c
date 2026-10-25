/* SPDX-License-Identifier: MIT */
#include "qwen-route-capture.h"
#include <stdarg.h>
#include <stdio.h>

typedef struct { char *data; size_t capacity, size; bool valid; } line;

static void append(line *out, const char *format, ...) {
    if (!out->valid) return;
    va_list args;
    va_start(args, format);
    int n = vsnprintf(out->data + out->size, out->capacity - out->size,
                      format, args);
    va_end(args);
    if (n < 0 || (size_t)n >= out->capacity - out->size) {
        out->valid = false;
        return;
    }
    out->size += (size_t)n;
}

size_t lie_route_capture_format(char *data, size_t capacity, uint32_t sequence,
    const uint32_t *counts, const int32_t *map, size_t tiles,
    const lie_qwen_route_state *state) {
    if (!data || !capacity || !counts || !map || !state || !sequence ||
        sequence > LIE_ROUTE_CAPTURE_EVENTS || !state->mixed ||
        state->pair_rows != 128 || state->tile_rows != 48 ||
        tiles > 3 * lie_qwen_route_capacity(2048u * 10u, 512)) return 0;
    uint32_t total = 0;
    for (uint32_t e = 0; e < 512; ++e) {
        if (counts[e] > 2048) return 0;
        total += counts[e];
    }
    if (total != 2048u * 10u) return 0;
    line out = { data, capacity, 0, true };
    append(&out, "{\"schema\":\"synapse-lie.qwen-iq2-route-capture.v1\","
        "\"sequence\":%u,\"tokens\":2048,\"experts\":512,\"used\":10,"
        "\"performance_valid\":false,\"state\":{", sequence);
#define FIELD(name) append(&out, "\"" #name "\":%u,", state->name)
    FIELD(max_rows); FIELD(down_tiles); FIELD(tiles64); FIELD(pair_offset);
    FIELD(pair_tiles); FIELD(pair_rows); FIELD(tail_tiles); FIELD(tile_rows);
#undef FIELD
    append(&out, "\"tile_cols\":%d,\"mixed\":true},\"map_tiles\":%zu,"
        "\"counts\":[", state->tile_cols, tiles);
    for (uint32_t e = 0; e < 512; ++e)
        append(&out, "%s%u", e ? "," : "", counts[e]);
    append(&out, "],\"map\":[");
    for (size_t i = 0; i < tiles; ++i)
        append(&out, "%s%d", i ? "," : "", map[i]);
    append(&out, "]}\n");
    return out.valid ? out.size : 0;
}
