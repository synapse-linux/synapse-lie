/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_VISION_PREPARE_H
#define LIE_QWEN_VISION_PREPARE_H

#include "lie/qwen_vision_prompt_scope.h"
#include "lie/vision.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The tokenizer supplies one allocated ID array per call. Release is called
 * even when an encode operation fails after publishing a partial array. */
typedef struct {
    void *context;
    lie_status (*encode_alloc)(void *, const char *, size_t, uint32_t **,
                               size_t *, lie_error *);
    void (*release_ids)(void *, uint32_t **);
} lie_qwen_vision_token_callbacks;

typedef struct {
    const char *rendered;
    size_t rendered_bytes;
    const size_t *image_offsets;
    const lie_image_input *images;
    size_t image_count;
    size_t stable_prefix_bytes;
    const char *encoder_identity;
    size_t encoder_identity_bytes;
    uint32_t max_context;
} lie_qwen_vision_prepare_request;

/* Views borrow scope. The caller adopts scope on success and must close it
 * only after every queued image consumer has retired. Failure leaves out
 * unchanged and frees all intermediate token, RGB8 and identity buffers. */
typedef struct {
    lie_qwen_vision_prompt_scope *scope;
    const uint32_t *tokens;
    size_t token_count;
    const lie_qwen_image_grid *grids;
    size_t grid_count;
    size_t stable_prefix_tokens;
} lie_qwen_vision_prepared;

lie_status lie_qwen_vision_prepare_rendered(
    const lie_qwen_vision_prepare_request *,
    const lie_qwen_vision_token_callbacks *, lie_qwen_vision_prepared *,
    lie_error *);

#ifdef __cplusplus
}
#endif
#endif
