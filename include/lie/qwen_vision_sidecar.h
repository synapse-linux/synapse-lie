/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_VISION_SIDECAR_H
#define LIE_QWEN_VISION_SIDECAR_H
#include "lie/gguf_reader.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Immutable lookup view for the original Qwen3.8 Vision projector contract.
 * The source and all returned records stay borrowed for the call. This host
 * validation does not read tensor payloads, allocate device memory or run HIP. */
typedef const lie_gguf_meta_value *(*lie_qwen_vision_meta_lookup)(
    const void *, const char *);
typedef const lie_gguf_tensor_record *(*lie_qwen_vision_tensor_lookup)(
    const void *, const char *);
typedef struct {
    const void *context;
    lie_qwen_vision_meta_lookup metadata;
    lie_qwen_vision_tensor_lookup tensor;
    size_t tensor_count;
    const lie_gguf_region *regions;
    size_t region_count;
} lie_qwen_vision_sidecar_source;

lie_status lie_qwen_vision_sidecar_validate(
    const lie_qwen_vision_sidecar_source *, uint32_t output_width,
    bool decode_bf16_weights, lie_error *);
/* Selected provider call: borrows the already opened C17 GGUF reader. */
lie_status lie_qwen_vision_sidecar_validate_reader(
    const lie_gguf_reader *, uint32_t output_width,
    bool decode_bf16_weights, lie_error *);

#ifdef __cplusplus
}
#endif
#endif
