/* SPDX-License-Identifier: MIT */
#ifndef LIE_WEIGHT_UPLOAD_H
#define LIE_WEIGHT_UPLOAD_H
#include "lie/status.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Original selected pipeline: FIFO32, sixteen readers/queues, 16MiB chunks,
 * 4096-byte direct-I/O alignment. No model arithmetic or mapped-payload read. */
enum {LIE_WEIGHT_UPLOAD_READERS=16,LIE_WEIGHT_UPLOAD_QUEUE=32,
      LIE_WEIGHT_UPLOAD_ALIGNMENT=4096,LIE_WEIGHT_UPLOAD_CHUNK=16*1024*1024};
typedef struct lie_weight_upload lie_weight_upload;
typedef struct {int descriptor;uint64_t bytes;} lie_weight_upload_region;
typedef struct {
    void *context;
    /* Partial returned resources transfer even on failure. Creator invokes
     * allocation/release; a reader invokes copy/drain on its own borrowed queue.
     * Callbacks must not throw. Destination remains owned through checked close. */
    lie_status (*host_allocate)(void *,size_t,void **,lie_error *);
    lie_status (*stream_create)(void *,void **,lie_error *);
    lie_status (*copy)(void *,void *,void *,const void *,size_t,lie_error *);
    lie_status (*drain)(void *,void *,lie_error *);
    lie_status (*stream_release)(void *,void *,lie_error *);
    lie_status (*host_release)(void *,void *,lie_error *);
} lie_weight_upload_operations;
/* Failure can return a retained partial owner. Borrowed region descriptors are
 * duplicated; close only the returned owner's descriptors/threads/resources. */
lie_status lie_weight_upload_open(const lie_weight_upload_region *,size_t,
    const lie_weight_upload_operations *,lie_weight_upload **,lie_error *);
lie_status lie_weight_upload_copy(lie_weight_upload *,uint32_t,uint64_t,size_t,
    void *destination,lie_error *);
lie_status lie_weight_upload_finish(lie_weight_upload *,lie_error *);
/* Joins readers, completes uncertain transfers, then streams/pinned storage,
 * duplicated descriptors and synchronization metadata. Failure retains owner.
 * Work errors and close errors stay distinct; close never replays a read/copy. */
lie_status lie_weight_upload_close(lie_weight_upload **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
