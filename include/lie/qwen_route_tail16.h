/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_ROUTE_TAIL16_H
#define LIE_QWEN_ROUTE_TAIL16_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t tokens, used, tile_rows, down_tiles;
} lie_qwen_route_tail16_request;
typedef struct {
    uint32_t native_tiles, tail_tiles, tail_offset;
    uint32_t signed_index_fallback_tiles;
    size_t map_tiles;
} lie_qwen_route_tail16_plan;

/* Internal qualification mechanism, not a model/phase admission policy.
 * Counts have already crossed the caller's existing readback boundary. Source
 * down descriptors must be the canonical expert-major stride48 map emitted by
 * lie_qwen_route_prepare. Destination contains stable native48 descriptors,
 * then stable rebased native16 descriptors, then the unchanged appended map.
 * Only a padded remainder of exactly16 moves to native16. Its tile index is
 * multiplied by3, preserving its expert-local offset. The device decodes the
 * index with a signed shift: a rebase above INT16_MAX stays native48.
 *
 * No allocation, device access, wait or numerical conversion. All spans must
 * be readable/writable for their declared lengths, naturally aligned and
 * pairwise disjoint (including request and plan). Inputs are borrowed and
 * unchanged. No pointer is retained. Refusal leaves destination and plan
 * unchanged. On success exactly map_tiles entries are written; extra capacity
 * is untouched. A later asynchronous upload/consumer must retain its workspace
 * until completion; this synchronous helper does not establish GPU lifetime.
 */
bool lie_qwen_route_tail16_prepare(const lie_qwen_route_tail16_request *,
                                  const uint32_t *counts, size_t experts,
                                  const int32_t *source, size_t map_tiles,
                                  int32_t *destination, size_t capacity,
                                  lie_qwen_route_tail16_plan *);
#ifdef __cplusplus
}
#endif
#endif
