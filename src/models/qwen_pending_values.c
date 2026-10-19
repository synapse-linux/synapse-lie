/* SPDX-License-Identifier: MIT */
#include "lie/qwen_pending_values.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
lie_status lie_qwen_pending_values_append(lie_qwen_pending_values *values,
    const void *value, size_t element_size) {
    if (!values || !value || !element_size ||
        (values->element_size && values->element_size != element_size) ||
        values->count > values->capacity ||
        (values->data != NULL) != (values->capacity != 0) ||
        values->capacity > (size_t)PTRDIFF_MAX / element_size ||
        values->count == (size_t)PTRDIFF_MAX / element_size)
        return LIE_INVALID;
    if (values->count == values->capacity) {
        size_t capacity = values->capacity ? values->capacity * 2 : 1;
        if (capacity < values->capacity ||
            capacity > (size_t)PTRDIFF_MAX / element_size)
            capacity = (size_t)PTRDIFF_MAX / element_size;
        if (capacity <= values->capacity) return LIE_INVALID;
        void *data = malloc(capacity * element_size);
        if (!data) return LIE_RESOURCE_LIMIT;
        if (values->count)
            memcpy(data, values->data, values->count * element_size);
        /* The source may be a live element in this buffer. Copy it before
         * retiring the prior allocation, like vector's reallocation path. */
        memcpy((unsigned char *)data + values->count * element_size,
            value, element_size);
        free(values->data);
        values->data = data;
        values->capacity = capacity;
    } else {
        memcpy((unsigned char *)values->data +
            values->count * element_size, value, element_size);
    }
    values->element_size = element_size;
    ++values->count;
    return LIE_OK;
}
const void *lie_qwen_pending_values_at(const lie_qwen_pending_values *values,
    size_t index) {
    if (!values || index >= values->count || !values->data ||
        !values->element_size) return NULL;
    return (const unsigned char *)values->data + index * values->element_size;
}
void lie_qwen_pending_values_release(lie_qwen_pending_values *values) {
    if (!values) return;
    free(values->data);
    *values = (lie_qwen_pending_values){0};
}
