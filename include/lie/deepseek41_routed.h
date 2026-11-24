/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_ROUTED_H
#define LIE_DEEPSEEK41_ROUTED_H
#include "lie/deepseek41_device.h"
#include "lie/deepseek41_experts.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const void *gate, *up, *down;
} lie_deepseek41_routed_slot;

/* Project one route from the core loan. The key and route index must come
 * from the same request as the view. This checks type, bounds and alignment.
 * Each slot contains the device addresses from the loan, in original GGUF
 * layout. Retain the loan and uploaded slot table through stream retirement. */
lie_status lie_deepseek41_routed_slot_bind(const lie_deepseek41_gguf_catalog *,
    uint64_t model_domain, uint32_t key, const lie_expert_view *, uint32_t route,
    const uint64_t arena_bytes[LIE_DEEPSEEK41_EXPERT_PARTS], lie_deepseek41_routed_slot *, lie_error *);

/* Converts the core's view of one submitted window into upload staging.
 * keys is the same ordered window that the provider gave to core. On
 * failure, discard the whole staging table, which may contain a prefix. */
lie_status lie_deepseek41_routed_slots_bind(const lie_deepseek41_gguf_catalog *,
    uint64_t model_domain, uint32_t layer, const uint32_t *keys, uint32_t count, const lie_expert_view *,
    const uint64_t arena_bytes[LIE_DEEPSEEK41_EXPERT_PARTS], lie_deepseek41_routed_slot *, uint32_t capacity,
    lie_error *);

typedef struct {
    lie_deepseek41_device_span normalized, weights, slots, input_q8, middle, output, lane_carry;
} lie_deepseek41_routed_buffers;

typedef struct {
    size_t normalized_bytes, weight_bytes, slot_bytes, input_q8_bytes, middle_bytes, output_bytes;
    size_t carry_bytes;
    uint32_t first_row;
    lie_gpu_launch_grid quantize, gate_up, down, down_tail;
} lie_deepseek41_routed_plan;

/* The caller supplies a device slot table of rows * 6 checked entries
 * in token-major router order, and weights in that same order. The input
 * is the finite F32-backed BF16 output of the FFN normalization. Only the
 * gate/up input is quantized. The middle and routed output stay in F32. */
bool lie_deepseek41_routed_plan_make(uint32_t rows, lie_deepseek41_routed_plan *);
bool lie_deepseek41_routed_bind(uint32_t rows, const lie_deepseek41_routed_buffers *,
    lie_deepseek41_routed_plan *);
bool lie_hip_deepseek41_routed(uint32_t rows, const lie_deepseek41_routed_buffers *, void *stream);

/* Compact execution of consecutive route windows. normalized, weights
 * and output span the full batch. The slot table holds only this window's
 * count entries, starting at index zero. input_q8 and middle are compact
 * scratch. One persistent lane_carry row covers a split between experts.
 * Submit ranges in increasing, gap-free order on one stream. The output
 * for a row is published only when its last expert has been processed.
 * A failed enqueue requires retirement and cancellation, never replay. */
bool lie_deepseek41_routed_window_bind(uint32_t rows, uint32_t first, uint32_t count,
    const lie_deepseek41_routed_buffers *, lie_deepseek41_routed_plan *);
bool lie_hip_deepseek41_routed_window(uint32_t rows, uint32_t first, uint32_t count,
    const lie_deepseek41_routed_buffers *, void *stream);

/* Sizes a reusable arena for any nonempty window up to capacity entries,
 * including carry. The returned launch grids are zero. */
bool lie_deepseek41_routed_window_storage(uint32_t rows, uint32_t capacity, lie_deepseek41_routed_plan *);
#ifdef __cplusplus
}
#endif
#endif
