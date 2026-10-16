/* SPDX-License-Identifier: MIT */
#include "gpu_buffer_registry.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
lie_glm53_gpu_buffer *lie_glm53_gpu_buffer_new(struct lie_glm53_gpu *owner) {
    lie_glm53_gpu_buffer *buffer = calloc(1, sizeof(*buffer));
    if (buffer) buffer->owner = owner;
    return buffer;
}
void lie_glm53_gpu_buffer_discard(lie_glm53_gpu_buffer *buffer) {
    free(buffer);
}
void lie_glm53_gpu_buffer_link(lie_glm53_gpu_buffer_registry *registry,
    lie_glm53_gpu_buffer *buffer) {
    buffer->next = registry->head;
    registry->head = buffer;
}
lie_status lie_glm53_gpu_buffer_registry_retire(
    lie_glm53_gpu_buffer_registry *registry,
    lie_glm53_gpu_buffer_release release, void *context, lie_error *error) {
    if (!registry || !release) {
        if (error) snprintf(error->message, sizeof(error->message),
            "%s", "Invalid GLM GPU buffer registry retirement");
        return LIE_INVALID;
    }
    while (registry->head) {
        lie_glm53_gpu_buffer *buffer = registry->head;
        lie_status status = release(context, buffer, error);
        if (status != LIE_OK) return status;
        registry->head = buffer->next;
        free(buffer);
    }
    return LIE_OK;
}
size_t lie_glm53_gpu_buffer_registry_owned_bytes(
    const lie_glm53_gpu_buffer_registry *registry) {
    size_t bytes = 0;
    if (registry) for (const lie_glm53_gpu_buffer *b = registry->head; b; b = b->next) {
        if (bytes > SIZE_MAX - sizeof(*b)) return SIZE_MAX;
        bytes += sizeof(*b);
    }
    return bytes;
}
