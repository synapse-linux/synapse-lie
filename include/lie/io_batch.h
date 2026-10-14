/* SPDX-License-Identifier: MIT */
#ifndef LIE_IO_BATCH_H
#define LIE_IO_BATCH_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Blocking dispatch for an I/O owner, never an HTTP/device thread. Each item
 * owns disjoint writable spans; shared bindings stay immutable. Dispatch must
 * finish EVERY invoked item before returning, including failure/cancellation.
 * No task may retain arguments after return. Used for reads, not model forward.
 * This small contract keeps weight formats independent of the worker policy. */
typedef lie_status (*lie_io_item)(void *,uint32_t,lie_error *);
typedef struct {
    void *context;
    lie_status (*run)(void *,uint32_t,lie_io_item,void *,lie_error *);
} lie_io_batch;
#ifdef __cplusplus
}
#endif
#endif
