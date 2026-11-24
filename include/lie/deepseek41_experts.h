/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_EXPERTS_H
#define LIE_DEEPSEEK41_EXPERTS_H
#include "lie/deepseek41_gguf.h"
#include "lie/expert_cache.h"
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t layer, expert, slot;
    const void *part[LIE_DEEPSEEK41_EXPERT_PARTS];
    lie_deepseek41_expert_part_plan format[LIE_DEEPSEEK41_EXPERT_PARTS];
} lie_deepseek41_expert_operand;

/* Maps the six distinct expert IDs returned by the model's already-completed
 * router into dense layer*384+expert cache keys, preserving router slot order.
 * The dense shared expert is not part of this routed key list. This is pure
 * route metadata: no router, inference, cache, I/O or scheduling. */
lie_status lie_deepseek41_route_keys(const lie_deepseek41_config *config,
    uint32_t layer,const uint32_t *expert_ids,size_t expert_count,
    uint32_t *out_keys,size_t capacity,lie_error *error);

/* Pure projection of one core-ready expert-cache route into V4.1's encoded
 * gate/up/down planes. Caller supplies the dense key from the same ordered
 * core region; slot numbers alone cannot establish source identity. The
 * cache/core owns readiness and the consumer loan. Caller supplies actual
 * allocation extents; no file,
 * allocation, device call, scheduling or lifetime transition occurs here. */
lie_status lie_deepseek41_expert_operand_project(
    const lie_deepseek41_gguf_catalog *catalog, uint64_t model_domain,
    uint32_t key, const lie_expert_view *ready_view, uint32_t route,
    const uint64_t arena_bytes[LIE_DEEPSEEK41_EXPERT_PARTS],
    lie_deepseek41_expert_operand *out, lie_error *error);
#ifdef __cplusplus
}
#endif
#endif
