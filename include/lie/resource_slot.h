/* SPDX-License-Identifier: MIT */
#ifndef LIE_RESOURCE_SLOT_H
#define LIE_RESOURCE_SLOT_H
#include "lie/status.h"
#include <stdbool.h>
#include <pthread.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Owns one opaque resource on its creator thread. A failed close retains the
 * exact object for an explicit retry. The callbacks must not throw. */
typedef lie_status (*lie_resource_slot_close_fn)(void *, void *, lie_error *);
typedef void (*lie_resource_slot_destroy_fn)(void *, void *);
typedef struct {
    pthread_t owner;
    void *object, *context;
    lie_resource_slot_close_fn close;
    lie_resource_slot_destroy_fn destroy;
    bool initialized, closing, complete;
} lie_resource_slot;

lie_status lie_resource_slot_init(lie_resource_slot *,
    lie_resource_slot_close_fn, lie_resource_slot_destroy_fn, void *, lie_error *);
lie_status lie_resource_slot_adopt(lie_resource_slot *, void *, lie_error *);
void *lie_resource_slot_borrow(const lie_resource_slot *);
lie_status lie_resource_slot_release(lie_resource_slot *, lie_error *);

#ifdef __cplusplus
}
#endif
#endif
