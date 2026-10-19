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
    bool initialized, closing, complete, failed, loading;
} lie_model_root;

lie_status lie_model_root_init(lie_model_root *, lie_model_root_close, void *,
                               lie_error *);
lie_status lie_model_root_acquire(lie_model_root *, lie_error *);
lie_status lie_model_root_release(lie_model_root *, lie_error *);
size_t lie_model_root_loans(const lie_model_root *);
/* Read-only creator-thread check for provider bridges. It does not imply
 * that load or inference is admitted. */
bool lie_model_root_on_owner_thread(const lie_model_root *);
/* Atomically reserve the public model loan and poison it before a model
 * constructor can publish partial resources. Complete only after all admitted
 * files and resources are sealed. On any early exit, abort retains the loan
 * and poison for the caller's checked close/retry. */
lie_status lie_model_root_begin_load(lie_model_root *, lie_error *);
lie_status lie_model_root_complete_load(lie_model_root *, lie_error *);
lie_status lie_model_root_abort_load(lie_model_root *, lie_error *);
/* Owner-only inference poison latch. A close callback may set failed while
 * closing; explicit last-close retry remains possible and does not clear it.
 * Construction may clear its provisional failed state only after publication. */
lie_status lie_model_root_set_failed(lie_model_root *, bool, lie_error *);
bool lie_model_root_failed(const lie_model_root *);
#ifdef __cplusplus
}
#endif
#endif
