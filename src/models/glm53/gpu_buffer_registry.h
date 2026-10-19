/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_GPU_BUFFER_REGISTRY_H
#define LIE_GLM53_GPU_BUFFER_REGISTRY_H
#include "lie/status.h"
#include <stdbool.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
struct lie_glm53_gpu;
typedef struct lie_glm53_gpu_buffer lie_glm53_gpu_buffer;
/* Original numerical leaf descriptor layout. Data is an address view; kind
 * and bytes describe ownership, not a change of stored scalar format. */
struct lie_glm53_gpu_buffer {
    struct lie_glm53_gpu *owner;
    lie_glm53_gpu_buffer *next;
    float *data;
    size_t bytes;
    unsigned kind; /* 0=allocation, 1=registered host, 2=borrowed view */
    const void *host;
    bool readonly;
};
typedef struct {
    lie_glm53_gpu_buffer *head;
} lie_glm53_gpu_buffer_registry;
typedef lie_status (*lie_glm53_gpu_buffer_release)(void *,
    const lie_glm53_gpu_buffer *, lie_error *);
/* Caller-serialized metadata only; no SDK, payload access, synchronization,
 * extra allocation or device policy. A pending node belongs to its creator
 * until link/discard. Link transfers it to this nonmovable registry and keeps
 * original LIFO retirement order. All fields are fixed before publication,
 * except the device-address result of a registered-host SDK binding. */
lie_glm53_gpu_buffer *lie_glm53_gpu_buffer_new(struct lie_glm53_gpu *);
void lie_glm53_gpu_buffer_discard(lie_glm53_gpu_buffer *);
void lie_glm53_gpu_buffer_link(lie_glm53_gpu_buffer_registry *,
    lie_glm53_gpu_buffer *);
/* SDK leaf retains the resource on failure. Failed nodes remain at the head;
 * successful prefixes are never repeated. Views call the same leaf but own no
 * device allocation. Drain/calling-thread/poison policy stays with the parent
 * C17 release plan and its existing HIP leaves. Callback must not throw/reenter.
 * Do not destroy or bypass a nonempty registry. */
lie_status lie_glm53_gpu_buffer_registry_retire(lie_glm53_gpu_buffer_registry *,
    lie_glm53_gpu_buffer_release, void *, lie_error *);
size_t lie_glm53_gpu_buffer_registry_owned_bytes(
    const lie_glm53_gpu_buffer_registry *);
#ifdef __cplusplus
}
#endif
#endif
