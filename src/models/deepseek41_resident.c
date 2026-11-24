/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_resident.h"
#include "deepseek41_catalog_internal.h"
#include "deepseek41_device_internal.h"
#include "deepseek41_model_internal.h"
#include <stdio.h>
#include <stdlib.h>

typedef struct { size_t offset, bytes; } range;

struct lie_deepseek41_resident_plan {
    const lie_gguf_file *file;
    lie_deepseek41_resident_sizes sizes;
    size_t directory_count;
    range directory[];
};

static lie_status fail(lie_error *error, lie_status status, const char *message) {
    if (error)
        snprintf(error->message, sizeof(error->message), "%s", message);
    return status;
}

static bool include_tensor(lie_deepseek41_resident_plan *plan, const lie_deepseek41_tensor *t,
    uint64_t limit) {
    if (!t->info)
        return t->index == SIZE_MAX;
    if (t->index >= plan->directory_count || plan->directory[t->index].bytes ||
        lie_gguf_file_tensor_at(plan->file, t->index) != t->info ||
        !t->info->data_bytes || t->info->rank > 2u ||
        t->info->data_offset > limit || t->info->data_bytes > limit - t->info->data_offset)
        return false;
    const size_t mask = LIE_DEEPSEEK41_RESIDENT_ALIGNMENT - 1u;
    if (t->info->data_bytes > SIZE_MAX - mask)
        return false;
    const size_t bytes = (size_t)t->info->data_bytes;
    const size_t padded = (bytes + mask) & ~mask;
    if (padded > SIZE_MAX - plan->sizes.arena_bytes)
        return false;
    plan->directory[t->index] = (range){plan->sizes.arena_bytes, bytes};
    plan->sizes.arena_bytes += padded;
    plan->sizes.payload_bytes += bytes;
    ++plan->sizes.tensors;
    return true;
}

static bool include_model(lie_deepseek41_resident_plan *plan, const lie_deepseek41_gguf_catalog *catalog,
    uint64_t limit) {
#define INCLUDE_GLOBAL(field) if (!include_tensor(plan, &catalog->field, limit)) return false;
    LIE_DEEPSEEK41_FIXED_GLOBAL_FIELDS(INCLUDE_GLOBAL)
#undef INCLUDE_GLOBAL
    for (uint32_t i = 0u; i < LIE_DEEPSEEK41_LAYERS; ++i) {
        const lie_deepseek41_layer_tensors *layer = &catalog->layers[i];
#define INCLUDE_LAYER(field) if (!include_tensor(plan, &layer->field, limit)) return false;
        LIE_DEEPSEEK41_FIXED_LAYER_FIELDS(INCLUDE_LAYER)
#undef INCLUDE_LAYER
    }
    return true;
}

lie_status lie_deepseek41_resident_plan_open(const lie_deepseek41_model_metadata *owner,
    lie_deepseek41_resident_plan **out, lie_error *error) {
    if (error)
        error->message[0] = 0;
    if (!owner || !out || *out)
        return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 resident plan arguments");
    lie_deepseek41_weight_layout layout;
    lie_status status = lie_deepseek41_model_weight_layout(owner, &layout, error);
    if (status != LIE_OK)
        return status;
    const size_t count = lie_gguf_tensor_count(owner->file);
    if (!count || count > LIE_GGUF_TENSOR_LIMIT)
        return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 resident tensor directory size");
    lie_deepseek41_resident_plan *plan = calloc(1, sizeof(*plan) + count * sizeof(range));
    if (!plan)
        return fail(error, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 resident plan");
    plan->file = owner->file;
    plan->directory_count = count;
    if (!include_model(plan, &owner->catalog, layout.resident_limit)) {
        free(plan);
        return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 fixed tensor range");
    }
    *out = plan;
    return LIE_OK;
}

void lie_deepseek41_resident_plan_close(lie_deepseek41_resident_plan **ptr) {
    if (ptr) {
        free(*ptr);
        *ptr = NULL;
    }
}

lie_deepseek41_resident_sizes lie_deepseek41_resident_plan_sizes(const lie_deepseek41_resident_plan *p) {
    return p ? p->sizes : (lie_deepseek41_resident_sizes){0};
}

bool lie_deepseek41_resident_plan_range(const lie_deepseek41_resident_plan *p, size_t tensor,
    size_t *offset, size_t *bytes) {
    if (!p || !offset || !bytes || tensor >= p->directory_count || !p->directory[tensor].bytes)
        return false;
    *offset = p->directory[tensor].offset;
    *bytes = p->directory[tensor].bytes;
    return true;
}

lie_status lie_deepseek41_resident_load(const lie_deepseek41_resident_plan *p,
    lie_deepseek41_device_span arena, void *staging, size_t staging_bytes,
    lie_deepseek41_resident_copy copy, void *context, lie_deepseek41_resident_binding *out, lie_error *error) {
    if (error)
        error->message[0] = 0;
    if (!p || !out || !copy || !staging || !staging_bytes)
        return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 resident load arguments");
    if (arena.bytes < p->sizes.arena_bytes)
        return fail(error, LIE_BUFFER_SMALL, "DeepSeek V4.1 resident arena is too small");
    const size_t chunk = staging_bytes < LIE_DEEPSEEK41_RESIDENT_TRANSFER_BYTES
        ? staging_bytes : LIE_DEEPSEEK41_RESIDENT_TRANSFER_BYTES;
    const lie_deepseek41_device_span spans[] = {arena, {staging, chunk}};
    const size_t need[] = {p->sizes.arena_bytes, chunk};
    const size_t alignment[] = {LIE_DEEPSEEK41_RESIDENT_ALIGNMENT, 1u};
    if (!lie_deepseek41_spans_valid(spans, need, alignment, 2u))
        return fail(error, LIE_INVALID, "Invalid or overlapping DeepSeek V4.1 resident transfer spans");
    for (size_t i = 0; i < p->directory_count; ++i) {
        const range entry = p->directory[i];
        for (size_t done = 0; done < entry.bytes;) {
            size_t bytes = entry.bytes - done;
            if (bytes > chunk)
                bytes = chunk;
            lie_status status = lie_gguf_tensor_read(p->file, i, done, staging, bytes, error);
            if (status != LIE_OK)
                return status;
            void *dest = (void *)((uintptr_t)arena.data + entry.offset + done);
            status = copy(context, dest, staging, bytes, error);
            if (status != LIE_OK)
                return status;
            done += bytes;
        }
    }
    const lie_status status = lie_gguf_file_check(p->file, error);
    if (status == LIE_OK)
        *out = (lie_deepseek41_resident_binding){p, arena};
    return status;
}

bool lie_deepseek41_resident_view(const lie_deepseek41_resident_binding *binding,
    const lie_deepseek41_tensor *tensor, lie_deepseek41_device_span *out) {
    if (!binding || !binding->plan || !binding->arena.data || !tensor || !tensor->info || !out ||
        lie_gguf_file_tensor_at(binding->plan->file, tensor->index) != tensor->info)
        return false;
    size_t offset, bytes;
    if (!lie_deepseek41_resident_plan_range(binding->plan, tensor->index, &offset, &bytes) ||
        offset > binding->arena.bytes || bytes > binding->arena.bytes - offset ||
        (uintptr_t)binding->arena.data > UINTPTR_MAX - offset - bytes)
        return false;
    *out = (lie_deepseek41_device_span){(void *)((uintptr_t)binding->arena.data + offset), bytes};
    return true;
}
