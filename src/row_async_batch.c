/* SPDX-License-Identifier: MIT */
/* First-party C17 syscall adapter; no liburing dependency or kernel code copy. */
#define _GNU_SOURCE
#include "row_async_batch.h"
#include <errno.h>
#include <limits.h>
#include <linux/io_uring.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

struct lie_row_async_batch {
    int fd, poisoned;
    bool uncertain;
    size_t row_bytes, owned, sq_bytes, cq_bytes, entry_bytes;
    void *sq, *cq;
    struct io_uring_sqe *entries;
    unsigned *sq_head, *sq_tail, *sq_mask, *sq_array, *sq_dropped;
    unsigned *cq_head, *cq_tail, *cq_mask, *cq_overflow;
    struct io_uring_cqe *completions;
    unsigned char data[];
};

static unsigned acquire(const unsigned *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static void release(unsigned *p, unsigned value) { __atomic_store_n(p, value, __ATOMIC_RELEASE); }
static size_t rounded(size_t bytes, size_t page) { return (bytes + page - 1) / page * page; }
static void *at(void *p, unsigned offset) { return (unsigned char *)p + offset; }

/* No SQ polling or other submitter exists. Unconsumed entries cannot run after
 * the tail is reset to the acquired head. Cancel only this private ring. */
static int quiesce(lie_row_async_batch *b) {
    if (!b->uncertain)
        return 0;
    release(b->sq_tail, acquire(b->sq_head));
    struct io_uring_sync_cancel_reg cancel = {
        .fd = -1, .flags = IORING_ASYNC_CANCEL_ANY | IORING_ASYNC_CANCEL_ALL,
        .timeout = {.tv_sec = 5, .tv_nsec = 0}};
    long result;
    do {
        result = syscall(SYS_io_uring_register, b->fd, (unsigned)IORING_REGISTER_SYNC_CANCEL,
                         (void *)&cancel, 1u);
    } while (result < 0 && errno == EINTR);
    if (result < 0 && errno != ENOENT)
        return errno;
    /* Cancellation has finished or no issued operation remains. Completion
     * records are discarded only after the kernel no longer owns data buffers. */
    release(b->cq_head, acquire(b->cq_tail));
    b->uncertain = false;
    return 0;
}

int lie_row_async_batch_close(lie_row_async_batch **owner) {
    if (!owner || !*owner)
        return 0;
    lie_row_async_batch *b = *owner;
    int error = quiesce(b);
    if (error)
        return error;
    if (b->fd >= 0) {
        int fd = b->fd;
        b->fd = -1; /* A failed Linux close must not reuse its descriptor number. */
        if (close(fd))
            return errno;
    }
    if (b->entries && munmap(b->entries, b->entry_bytes))
        return errno;
    b->entries = NULL;
    if (b->cq && b->cq != b->sq && munmap(b->cq, b->cq_bytes))
        return errno;
    b->cq = NULL;
    if (b->sq && munmap(b->sq, b->sq_bytes))
        return errno;
    b->sq = NULL;
    free(b);
    *owner = NULL;
    return 0;
}

int lie_row_async_batch_create(size_t row_bytes, size_t budget, lie_row_async_batch **out) {
    if (!out || !row_bytes || row_bytes > 131072)
        return EINVAL;
    size_t base = sizeof(lie_row_async_batch) + LIE_ROW_ASYNC_WIDTH * row_bytes;
    if (base > budget)
        return ENOMEM;
    lie_row_async_batch *b = calloc(1, base);
    if (!b)
        return ENOMEM;
    b->fd = -1;
    b->row_bytes = row_bytes;
    struct io_uring_params p = {0};
    int error = 0;
    b->fd = (int)syscall(SYS_io_uring_setup, (unsigned)LIE_ROW_ASYNC_WIDTH, &p);
    if (b->fd < 0) {
        error = errno;
        goto fail;
    }
    if (!(p.features & IORING_FEAT_NODROP) || p.sq_entries < LIE_ROW_ASYNC_WIDTH ||
        p.sq_entries > 1024 || p.cq_entries < LIE_ROW_ASYNC_WIDTH || p.cq_entries > 2048 ||
        p.sq_off.array > 65536 || p.cq_off.cqes > 65536) {
        error = EOPNOTSUPP;
        goto fail;
    }
    /* Bounds apply to this ring's fallback pool, not to global host settings.
     * The unbounded class is unused: only regular-file READ is submitted. */
    unsigned workers[2] = {1, 1};
    if (syscall(SYS_io_uring_register, b->fd, (unsigned)IORING_REGISTER_IOWQ_MAX_WORKERS,
                (void *)workers, 2u) < 0) {
        error = errno;
        goto fail;
    }
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || page > 1048576) {
        error = EINVAL;
        goto fail;
    }
    b->sq_bytes = rounded(p.sq_off.array + p.sq_entries * sizeof(unsigned), (size_t)page);
    b->cq_bytes = rounded(p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe), (size_t)page);
    b->entry_bytes = rounded(p.sq_entries * sizeof(struct io_uring_sqe), (size_t)page);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (b->cq_bytes > b->sq_bytes)
            b->sq_bytes = b->cq_bytes;
        b->cq_bytes = 0;
    }
    b->owned = base + b->sq_bytes + b->cq_bytes + b->entry_bytes;
    if (b->owned > budget) {
        error = ENOMEM;
        goto fail;
    }
    b->sq = mmap(NULL, b->sq_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, b->fd, IORING_OFF_SQ_RING);
    if (b->sq == MAP_FAILED) { b->sq = NULL; error = errno; goto fail; }
    if (b->cq_bytes) {
        b->cq = mmap(NULL, b->cq_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, b->fd, IORING_OFF_CQ_RING);
        if (b->cq == MAP_FAILED) { b->cq = NULL; error = errno; goto fail; }
    } else
        b->cq = b->sq;
    b->entries = mmap(NULL, b->entry_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, b->fd, IORING_OFF_SQES);
    if (b->entries == MAP_FAILED) { b->entries = NULL; error = errno; goto fail; }
    b->sq_head = at(b->sq, p.sq_off.head);
    b->sq_tail = at(b->sq, p.sq_off.tail);
    b->sq_mask = at(b->sq, p.sq_off.ring_mask);
    b->sq_array = at(b->sq, p.sq_off.array);
    b->sq_dropped = at(b->sq, p.sq_off.dropped);
    b->cq_head = at(b->cq, p.cq_off.head);
    b->cq_tail = at(b->cq, p.cq_off.tail);
    b->cq_mask = at(b->cq, p.cq_off.ring_mask);
    b->cq_overflow = at(b->cq, p.cq_off.overflow);
    b->completions = at(b->cq, p.cq_off.cqes);
    *out = b;
    return 0;
fail:
    if (lie_row_async_batch_close(&b))
        *out = b; /* Checked cleanup, including partial create, preserves owner. */
    return error;
}

size_t lie_row_async_batch_owned(const lie_row_async_batch *b) { return b ? b->owned : 0; }

int lie_row_async_batch_read(lie_row_async_batch *b, int fd, const uint64_t *offsets,
                            size_t count, lie_row_async_result *out) {
    if (!b || fd < 0 || !offsets || !out || !count || count > LIE_ROW_ASYNC_WIDTH)
        return EINVAL;
    for (size_t i = 0; i < count; ++i)
        if (offsets[i] > INT64_MAX - b->row_bytes)
            return EINVAL;
    for (size_t i = 0; i < count; ++i)
        out[i] = (lie_row_async_result){0};
    if (b->poisoned)
        return b->poisoned;
    bool done[LIE_ROW_ASYNC_WIDTH] = {0}, active[LIE_ROW_ASYNC_WIDTH] = {0};
    size_t left = count;
    int error = 0;
    while (left) {
        unsigned head = acquire(b->sq_head), tail = acquire(b->sq_tail), expected = 0;
        if (head != tail || acquire(b->cq_head) != acquire(b->cq_tail) ||
            acquire(b->sq_dropped) || acquire(b->cq_overflow)) {
            error = EIO;
            goto broken;
        }
        for (size_t i = 0; i < count; ++i) {
            if (done[i])
                continue;
            unsigned slot = tail & *b->sq_mask;
            struct io_uring_sqe *e = b->entries + slot;
            *e = (struct io_uring_sqe){.opcode = IORING_OP_READ, .fd = fd,
                .off = offsets[i] + out[i].bytes,
                .addr = (uintptr_t)(b->data + i * b->row_bytes + out[i].bytes),
                .len = (unsigned)(b->row_bytes - out[i].bytes), .user_data = i + 1};
            b->sq_array[slot] = slot;
            ++tail;
            ++expected;
            active[i] = true;
        }
        b->uncertain = true;
        release(b->sq_tail, tail);
        unsigned completed = 0;
        while (completed < expected) {
            unsigned submit = tail - acquire(b->sq_head);
            long rc = syscall(SYS_io_uring_enter, b->fd, submit, 1u,
                              (unsigned)IORING_ENTER_GETEVENTS, NULL, (size_t)0);
            if (rc < 0 && errno != EINTR) {
                error = errno;
                goto broken;
            }
            unsigned c_head = acquire(b->cq_head), c_tail = acquire(b->cq_tail);
            while (c_head != c_tail) {
                struct io_uring_cqe c = b->completions[c_head & *b->cq_mask];
                if (!c.user_data || c.user_data > count || !active[c.user_data - 1]) {
                    error = EIO;
                    goto broken;
                }
                size_t i = (size_t)c.user_data - 1;
                active[i] = false;
                ++completed;
                ++out[i].calls;
                if (c.res < 0 && c.res != -EINTR)
                    out[i].error = -c.res;
                else if (!c.res || c.res > (int)(b->row_bytes - out[i].bytes))
                    out[i].error = EIO;
                else if (c.res > 0)
                    out[i].bytes += (unsigned)c.res;
                if (out[i].error || out[i].bytes == b->row_bytes) {
                    done[i] = true;
                    --left;
                }
                release(b->cq_head, ++c_head);
            }
        }
        b->uncertain = false;
    }
    if (acquire(b->sq_head) != acquire(b->sq_tail) ||
        acquire(b->cq_head) != acquire(b->cq_tail) || acquire(b->sq_dropped) || acquire(b->cq_overflow)) {
        error = EIO;
        b->uncertain = true;
        goto broken;
    }
    for (size_t i = 0; i < count; ++i)
        if (!out[i].error)
            out[i].data = b->data + i * b->row_bytes;
    return 0;
broken:
    b->poisoned = error;
    b->uncertain = true;
    /* Retain the entire allocation if cancellation fails. The caller's output
     * was never a kernel target; it can report failure without releasing ours. */
    (void)quiesce(b);
    return error;
}
