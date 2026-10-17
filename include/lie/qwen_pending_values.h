/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_PENDING_VALUES_H
#define LIE_QWEN_PENDING_VALUES_H
#include "lie/status.h"
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Request-local storage for trivially copyable numerical proposal records.
 * C17 owns allocation and retirement; the provider lends each record's bytes
 * and keeps its numerical interpretation. Callers serialize all access and
 * retire borrowed element views before append, which may move the storage. */
typedef struct {
    void *data;
    size_t count, capacity, element_size;
} lie_qwen_pending_values;
lie_status lie_qwen_pending_values_append(lie_qwen_pending_values *,
    const void *value, size_t element_size);
const void *lie_qwen_pending_values_at(const lie_qwen_pending_values *,
    size_t index);
void lie_qwen_pending_values_release(lie_qwen_pending_values *);
#ifdef __cplusplus
}
#endif
#endif
