/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_RESIDENT_H
#define LIE_DEEPSEEK41_RESIDENT_H
#include "lie/deepseek41_model.h"
#include "lie/deepseek41_device.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_DEEPSEEK41_RESIDENT_ALIGNMENT 256u
#define LIE_DEEPSEEK41_RESIDENT_TRANSFER_BYTES (16u * 1024u * 1024u)

typedef struct lie_deepseek41_resident_plan lie_deepseek41_resident_plan;
typedef struct {
    size_t tensors, payload_bytes, arena_bytes;
} lie_deepseek41_resident_sizes;

/* Metadata-only layout of the fixed tensors in the language graph. The
 * plan borrows the model owner and excludes routed experts, disk Engram
 * tables and separately loaded vision encoder weights. */
lie_status lie_deepseek41_resident_plan_open(const lie_deepseek41_model_metadata *,
    lie_deepseek41_resident_plan **, lie_error *);
void lie_deepseek41_resident_plan_close(lie_deepseek41_resident_plan **);
lie_deepseek41_resident_sizes lie_deepseek41_resident_plan_sizes(const lie_deepseek41_resident_plan *);
bool lie_deepseek41_resident_plan_range(const lie_deepseek41_resident_plan *, size_t tensor,
    size_t *arena_offset, size_t *bytes);

/* copy consumes the complete staging chunk before returning, including on
 * failure. It must not borrow staging beyond the call. */
typedef lie_status (*lie_deepseek41_resident_copy)(void *context, void *device,
    const void *source, size_t bytes, lie_error *);
typedef struct {
    const lie_deepseek41_resident_plan *plan;
    lie_deepseek41_device_span arena;
} lie_deepseek41_resident_binding;

/* Runs only at model startup after admission. The caller owns an exclusive
 * unpublished arena and staging buffer. Failure leaves out unchanged and
 * invalidates the arena's contents. The completed binding borrows the plan
 * and arena. Staging is reusable after this call returns. */
lie_status lie_deepseek41_resident_load(const lie_deepseek41_resident_plan *,
    lie_deepseek41_device_span arena, void *staging, size_t staging_bytes, lie_deepseek41_resident_copy, void *context,
    lie_deepseek41_resident_binding *, lie_error *);
lie_status lie_hip_deepseek41_resident_load(const lie_deepseek41_resident_plan *,
    lie_deepseek41_device_span arena, void *staging, size_t staging_bytes,
    lie_deepseek41_resident_binding *, lie_error *);
bool lie_deepseek41_resident_view(const lie_deepseek41_resident_binding *,
    const lie_deepseek41_tensor *, lie_deepseek41_device_span *);
#ifdef __cplusplus
}
#endif
#endif
