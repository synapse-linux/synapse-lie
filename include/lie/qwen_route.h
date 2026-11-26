/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_ROUTE_H
#define LIE_QWEN_ROUTE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Host routing metadata belongs to one executor. No process-global hints,
 * device reads, allocation or synchronization occur in this contract. */
typedef struct {
    int32_t max_rows, tile_cols;
} lie_qwen_route_limits;
typedef struct {
    uint32_t max_rows, down_tiles, tiles64, pair_offset, pair_tiles, pair_rows;
    uint32_t tail_tiles, tile_rows;
    int32_t tile_cols;
    bool mixed;
} lie_qwen_route_state;
typedef struct { uint32_t wide, tail; } lie_qwen_route_spans;

void lie_qwen_route_reset(lie_qwen_route_state *);
size_t lie_qwen_route_capacity(size_t slots, uint32_t experts);
uint32_t lie_qwen_route_tile_rows(size_t slots, uint32_t experts);
int32_t lie_qwen_route_tile_cols(const uint32_t *counts, uint32_t experts);
lie_qwen_route_limits lie_qwen_route_limits_make(const lie_qwen_route_state *,
                                                 uint32_t tokens, uint32_t used,
                                                 uint32_t experts);
/* The map preserves original expert-major order, down tiles, appended64/128
 * spans and mixed wide-before-tail ordering. Capacity is the entire host map.
 * Refusal leaves map and output state unchanged. Counts are already read back
 * by the caller's original stream/event boundary. */
bool lie_qwen_route_prepare(const uint32_t *counts, uint32_t experts,
                            uint32_t tokens, uint32_t used, bool mixed_iq2,
                            int32_t *map, size_t capacity,
                            lie_qwen_route_state *state, size_t *upload_tiles);
/* Append the two existing widths in expert order. Bit 31 marks a 128-row
 * descriptor. The source spans remain available to the split-width down path.
 * Refusal leaves the map and upload count unchanged. */
bool lie_qwen_route_append_mixed_pair(int32_t *map, size_t capacity,
                                     const lie_qwen_route_state *, size_t *upload_tiles);
bool lie_qwen_route_mixed_tiles(const uint32_t *counts, uint32_t experts,
                                uint32_t tokens, uint32_t used, int32_t *map,
                                size_t capacity, lie_qwen_route_spans *);
#ifdef __cplusplus
}
#endif
#endif
