/* SPDX-License-Identifier: MIT */
#ifndef LIE_ROW_BACKING_H
#define LIE_ROW_BACKING_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Internal cold-load owner. The caller owns admission,
 * the source's immutability, disk budget, deadline and the private directory.
 * This is encoded weight storage, independent of request/KV caches. */
typedef enum {
    LIE_BACKING_OK, LIE_BACKING_INVALID, LIE_BACKING_UNAVAILABLE,
    LIE_BACKING_BUSY, LIE_BACKING_STALE, LIE_BACKING_LIMIT,
    LIE_BACKING_DEADLINE, LIE_BACKING_IO
} lie_backing_status;
typedef struct {
    int source_fd, directory_fd;
    uint64_t offset, length, maximum_bytes, minimum_free_bytes, deadline_ns;
    bool allow_create;
} lie_backing_options;
typedef struct {
    int descriptor;
    bool reused;
    uint64_t bytes, copy_ns, verify_ns;
    size_t scratch_bytes; /* Peak allocated scratch, excluding bounded stack. */
} lie_backing_result;

/* No path lookup or environment read, thread, numerical conversion, GPU call,
 * source mutation/advice, global cache eviction or implicit cleanup. The result
 * owns one read-only FD; initialize descriptor to -1. A failed open leaves the
 * result untouched. A reader
 * can reopen that FD and then release the result independently.
 *
 * Cache reuse requires the same source inode/size/mtime/ctime/range, sealed
 * backing identity and a complete receipt. First creation verifies every byte
 * against the source and the entire unencoded FIEMAP, then atomically publishes
 * a directory containing both data and receipt. Incomplete/changed artifacts
 * are never consumed or overwritten. Cache hits do not rehash model payload.
 * Competing builders return BUSY; no waiter is created. Deadline checks bound
 * issued chunks, not time spent inside an individual filesystem syscall. */
lie_backing_status lie_backing_open(const lie_backing_options *, lie_backing_result *);
/* Linux close relinquishes its number even on an error; do not retry it. */
lie_backing_status lie_backing_close(lie_backing_result *);
#ifdef __cplusplus
}
#endif
#endif
