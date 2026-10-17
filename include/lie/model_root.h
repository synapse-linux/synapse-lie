/* SPDX-License-Identifier: MIT */
#ifndef LIE_MODEL_ROOT_H
#define LIE_MODEL_ROOT_H
#include "lie/status.h"
#include <stdbool.h>
#include <stddef.h>
#include <pthread.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Zero-initialize before init. One model handle and each published
 * sequence/prompt hold one loan. The
 * creator thread alone may change the count. A failed last close keeps its
 * loan and opaque handle for retry; no provider object is released implicitly. */
typedef lie_status (*lie_model_root_close)(void *, lie_error *);
typedef struct {
    pthread_t owner;
    lie_model_root_close close;
    void *context;
    size_t loans;
    bool initialized, closing, complete;
} lie_model_root;

lie_status lie_model_root_init(lie_model_root *, lie_model_root_close, void *,
                               lie_error *);
lie_status lie_model_root_acquire(lie_model_root *, lie_error *);
lie_status lie_model_root_release(lie_model_root *, lie_error *);
size_t lie_model_root_loans(const lie_model_root *);
#ifdef __cplusplus
}
#endif
#endif
