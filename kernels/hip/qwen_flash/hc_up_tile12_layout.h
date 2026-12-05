/* SPDX-License-Identifier: MIT */
#pragma once
#include <stdbool.h>
#include <stdint.h>

/* The first two up-projection tiles contain 128 values each. The last 64
 * values always remain raw. One wave consumes four rows, one from each
 * stream, and reads their four contiguous descriptors. */
enum {
    HC_UP_TILE12_HIDDEN = 2560,
    HC_UP_TILE12_STREAMS = 4,
    HC_UP_TILE12_RANK = 320,
    HC_UP_TILE12_ROWS = HC_UP_TILE12_HIDDEN * HC_UP_TILE12_STREAMS,
    HC_UP_TILE12_ARENA = HC_UP_TILE12_ROWS * HC_UP_TILE12_RANK * 2,
    HC_UP_TILE12_TAIL_BYTES = 128,
    HC_UP_TILE12_TILE_BYTES = 256,
    HC_UP_TILE12_COMPACT_BYTES = 192,
    HC_UP_TILE12_COMPACT = 16,
    HC_UP_TILE12_TAG_MASK = 31,
    HC_UP_TILE12_FIRST_SHIFT = 22,
    HC_UP_TILE12_SECOND_SHIFT = 27,
    HC_UP_TILE12_OFFSET_MASK = (1u << HC_UP_TILE12_FIRST_SHIFT) - 1,
};

static inline uint32_t hc_up_tile12_directory_index(uint32_t hidden, uint32_t stream) {
    return hidden * HC_UP_TILE12_STREAMS + stream;
}

static inline uint32_t hc_up_tile12_bytes(uint32_t tag) {
    return tag & HC_UP_TILE12_COMPACT ? HC_UP_TILE12_COMPACT_BYTES : HC_UP_TILE12_TILE_BYTES;
}

static inline bool hc_up_tile12_tag_valid(uint32_t tag) {
    return tag == 0 || (tag >= HC_UP_TILE12_COMPACT && tag <= HC_UP_TILE12_TAG_MASK);
}

static inline bool hc_up_tile12_descriptor(uint32_t offset, uint32_t first_tag, uint32_t second_tag,
                                           uint32_t *descriptor) {
    if (!descriptor || (offset & 63) || !hc_up_tile12_tag_valid(first_tag) ||
        !hc_up_tile12_tag_valid(second_tag) ||
        offset > HC_UP_TILE12_ARENA - (hc_up_tile12_bytes(first_tag) +
            hc_up_tile12_bytes(second_tag) + HC_UP_TILE12_TAIL_BYTES)) return false;
    *descriptor = (offset >> 6) | (first_tag << HC_UP_TILE12_FIRST_SHIFT) |
                 (second_tag << HC_UP_TILE12_SECOND_SHIFT);
    return true;
}

static inline void hc_up_tile12_row(uint32_t descriptor, uint32_t offsets[3], uint32_t tags[2]) {
    tags[0] = (descriptor >> HC_UP_TILE12_FIRST_SHIFT) & HC_UP_TILE12_TAG_MASK;
    tags[1] = descriptor >> HC_UP_TILE12_SECOND_SHIFT;
    offsets[0] = (descriptor & HC_UP_TILE12_OFFSET_MASK) << 6;
    offsets[1] = offsets[0] + hc_up_tile12_bytes(tags[0]);
    offsets[2] = offsets[1] + hc_up_tile12_bytes(tags[1]);
}
