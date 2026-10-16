/* SPDX-License-Identifier: MIT */
/* Host descriptors and release spies only; no device or payload access. */
#include "../src/models/glm53/gpu_buffer_registry.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static bool allocation_fault;
void *__real_calloc(size_t, size_t);
void *__wrap_calloc(size_t count, size_t bytes) {
    return allocation_fault ? NULL : __real_calloc(count, bytes);
}
typedef struct {
    unsigned events[16], count, fail_at;
} recorder;
static lie_status release(void *context, const lie_glm53_gpu_buffer *b,
    lie_error *error) {
    recorder *r = context;
    r->events[r->count++] = b->kind;
    if (r->count == r->fail_at) {
        snprintf(error->message, sizeof(error->message), "%s", "retained SDK failure");
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
int main(void) {
    struct lie_glm53_gpu *owner = (struct lie_glm53_gpu *)(uintptr_t)0x1000;
    lie_glm53_gpu_buffer_registry registry = {0};
    lie_error error = {0};
    allocation_fault = true;
    assert(!lie_glm53_gpu_buffer_new(owner));
    allocation_fault = false;
    lie_glm53_gpu_buffer *pending = lie_glm53_gpu_buffer_new(owner);
    assert(pending && pending->owner == owner && !pending->data && !pending->next);
    assert(!pending->bytes && !pending->host && !pending->readonly && !pending->kind);
    assert(!lie_glm53_gpu_buffer_registry_owned_bytes(&registry));
    lie_glm53_gpu_buffer_discard(pending);
    lie_glm53_gpu_buffer_discard(NULL);
    for (unsigned failing = 0; failing <= 3; ++failing) {
        recorder events = {0};
        lie_glm53_gpu_buffer *nodes[3];
        for (unsigned i = 0; i < 3; ++i) {
            nodes[i] = lie_glm53_gpu_buffer_new(owner);
            assert(nodes[i]);
            nodes[i]->kind = i;
            nodes[i]->bytes = 1024;
            nodes[i]->host = (const void *)(uintptr_t)0x2000;
            nodes[i]->data = (float *)(uintptr_t)0x3000;
            lie_glm53_gpu_buffer_link(&registry, nodes[i]);
            assert(lie_glm53_gpu_buffer_registry_owned_bytes(&registry) ==
                (i + 1) * sizeof(*nodes[i]));
        }
        events.fail_at = failing;
        lie_status status = lie_glm53_gpu_buffer_registry_retire(&registry,
            release, &events, &error);
        if (failing) {
            assert(status == LIE_BACKEND_FAILED);
            assert(!strcmp(error.message, "retained SDK failure"));
            assert(registry.head == nodes[3 - failing]);
            assert(lie_glm53_gpu_buffer_registry_owned_bytes(&registry) ==
                (4 - failing) * sizeof(*nodes[0]));
            events.fail_at = 0;
            assert(lie_glm53_gpu_buffer_registry_retire(&registry, release,
                &events, &error) == LIE_OK);
        } else assert(status == LIE_OK);
        unsigned at = 0;
        for (unsigned step = 1; step <= 3; ++step) {
            assert(events.events[at++] == 3 - step);
            if (step == failing) assert(events.events[at++] == 3 - step);
        }
        assert(at == events.count && !registry.head);
        assert(!lie_glm53_gpu_buffer_registry_owned_bytes(&registry));
        assert(lie_glm53_gpu_buffer_registry_retire(&registry, release,
            &events, &error) == LIE_OK && events.count == at);
    }
    assert(lie_glm53_gpu_buffer_registry_retire(NULL, release, NULL, &error) == LIE_INVALID);
    assert(lie_glm53_gpu_buffer_registry_retire(&registry, NULL, NULL, &error) == LIE_INVALID);
    puts("CPU C17 GLM buffer registry: allocation refusal, LIFO, retained failures/retry and host accounting; no GPU");
}
