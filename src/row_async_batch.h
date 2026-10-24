/* SPDX-License-Identifier: MIT */
#ifndef LIE_ROW_ASYNC_BATCH_H
#define LIE_ROW_ASYNC_BATCH_H
#include <stddef.h>
#include <stdint.h>

/* Private qualification primitive, not a public backend or model interface.
 * One owning thread issues at most eight buffered regular-file reads. Results
 * borrow this object's encoded buffers until the next read or successful close.
 * No decoded output buffer is ever lent to the kernel. */
enum { LIE_ROW_ASYNC_WIDTH = 8 };
typedef struct lie_row_async_batch lie_row_async_batch;
typedef struct {
    const unsigned char *data;
    uint64_t calls, bytes;
    int error;
} lie_row_async_result;
int lie_row_async_batch_create(size_t row_bytes, size_t max_owned_bytes,
                                lie_row_async_batch **);
size_t lie_row_async_batch_owned(const lie_row_async_batch *);
/* descriptor must remain open and refer to immutable regular-file bytes until
 * close succeeds, including after a failed read. Offsets and count are copied
 * during this call. No concurrent calls. Every nonzero return invalidates data
 * pointers, but operation counts/errors remain observable for a valid batch.
 * An infrastructure error poisons the ring; it cannot be reused silently. */
int lie_row_async_batch_read(lie_row_async_batch *, int descriptor,
    const uint64_t *offsets, size_t count, lie_row_async_result *);
/* Synchronously retires issued operations before freeing their owned buffers.
 * On cancellation failure retains *owner and all kernel-visible storage for a
 * checked retry. Never closes the caller's backing-file descriptor. */
int lie_row_async_batch_close(lie_row_async_batch **owner);
#endif
