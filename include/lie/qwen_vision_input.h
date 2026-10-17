/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_VISION_INPUT_H
#define LIE_QWEN_VISION_INPUT_H
#include "lie/gpu_resources.h"
#include "lie/qwen_device_rope.h"
#include "lie/qwen_vision_layout.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_VISION_INPUT_ABI 1u
typedef struct lie_qwen_vision_input lie_qwen_vision_input;
typedef struct {
    void *context;
    /* Borrow source until a successful drain, including failed/partial copy.
     * Callbacks use the same bound queue as the transferred resource owner. */
    lie_status (*copy)(void *,void *destination,const void *source,size_t,lie_error *);
    lie_status (*drain)(void *,lie_error *);
} lie_qwen_vision_input_operations;
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_host_allocator allocator;
} lie_qwen_vision_input_options;
typedef struct {
    uint64_t device_bytes;
    size_t staging_bytes,capacity;
    uint32_t prefix_length;
    int32_t delta;
    bool failed,closing,pending,retired;
} lie_qwen_vision_input_info;
/* Host-only request policy. Encoder addresses are identity tokens; neither
 * function owns them, pixels, or a GPU resource. */
typedef struct {
    size_t image_index;
    uint32_t hidden_row,embedding_row,rows,image_rows;
} lie_qwen_vision_inject_slice;
lie_status lie_qwen_vision_input_reuse(bool previous_prompt,bool next_prompt,
    size_t next_images,const uint8_t *previous_identity,size_t previous_bytes,
    const uint8_t *next_identity,size_t next_bytes,
    const void *previous_encoder,const void *next_encoder,bool *reuse,lie_error *);
/* Layout must be the validated layout retained by the request. Output keeps
 * image order; no image encoding or GPU work occurs here. */
lie_status lie_qwen_vision_input_slices(const lie_qwen_image_grid *,size_t,
    uint32_t position,uint32_t count,lie_qwen_vision_inject_slice *,size_t,
    size_t *written,lie_error *);
/* Creator-thread C17 owner. Transfer memory only on successful open; open
 * issues no backend operation. Stream is borrowed until retirement. */
lie_status lie_qwen_vision_input_open(lie_gpu_resources **memory,void *stream,
    const lie_qwen_vision_input_operations *,const lie_qwen_vision_input_options *,
    lie_qwen_vision_input **out,lie_error *);
lie_status lie_qwen_vision_input_bind(lie_qwen_vision_input *,void *stream,lie_error *);
lie_status lie_qwen_vision_input_scale(lie_qwen_vision_input *,const float *frequencies,
    uint32_t rotary_dim,float attention,lie_error *);
lie_status lie_qwen_vision_input_restore(lie_qwen_vision_input *,
    const lie_qwen_image_grid *,size_t,lie_error *);
/* The owner retains the last successfully restored grid layout. This view is
 * stable until another successful restore or final close; failed restores
 * preserve the committed layout. Call on the creator thread. */
lie_status lie_qwen_vision_input_layout(const lie_qwen_vision_input *,
    const lie_qwen_image_grid **,size_t *,lie_error *);
/* Borrowed device descriptor, stable until retirement. Owner-thread view only;
 * failed owners cannot enqueue more work but retain exact cleanup addresses. */
const lie_qwen_device_rope *lie_qwen_vision_input_rope(const lie_qwen_vision_input *);
lie_status lie_qwen_vision_input_inspect(lie_qwen_vision_input *,lie_qwen_vision_input_info *,lie_error *);
/* Session graphs/users retire first. Retirement drains retained host sources
 * before freeing them; failed drain/free preserves the entire remaining owner.
 * Retired metadata stays inspectable and refuses mutation until final close. */
lie_status lie_qwen_vision_input_retire(lie_qwen_vision_input *,lie_error *);
lie_status lie_qwen_vision_input_close(lie_qwen_vision_input **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
