/* SPDX-License-Identifier: MIT */
/* The measured code never writes a weight byte. Each private file shares
 * its data extents with the validated source, but starts with its own
 * page cache. Linux drops the anonymous inode on the last close. */
#include <linux/fs.h>
#include <sys/ioctl.h>

enum { COLD_MAX = 1024 };
typedef struct {
    uint64_t rows, pp, primary, plain, calls, submit, ready, wait, collect;
} cold_event;

typedef struct {
    int primary, plain;
    bool opened;
    size_t count;
    cold_event events[COLD_MAX];
} cold_pair;

static bool cold_empty(void *view) {
    unsigned char mask[8192];
    for (size_t i = 0; i < SOURCE_BYTES / PAGE; i += sizeof(mask)) {
        size_t n = SOURCE_BYTES / PAGE - i;
        if (n > sizeof(mask)) n = sizeof(mask);
        if (mincore((unsigned char *)view + i * PAGE, n * PAGE, mask)) return false;
        for (size_t j = 0; j < n; ++j)
            if (mask[j] & 1u) return false;
    }
    return true;
}

static int cold_view(int source, uint64_t start, uint64_t *inode) {
    struct stat before, after;
    if (fstat(source, &before) || !S_ISREG(before.st_mode) ||
        before.st_size < (off_t)(start + SOURCE_BYTES)) return -1;
    int fd = open(".", O_TMPFILE | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    struct file_clone_range region = {
        .src_fd = source, .src_offset = start, .src_length = SOURCE_BYTES, .dest_offset = start
    };
    if (ioctl(fd, FICLONERANGE, &region) || fstat(fd, &after) ||
        after.st_size != (off_t)(start + SOURCE_BYTES) || after.st_nlink ||
        after.st_dev != before.st_dev || after.st_ino == before.st_ino) goto fail;
    void *view = mmap(NULL, SOURCE_BYTES, PROT_NONE, MAP_PRIVATE, fd, start);
    if (view == MAP_FAILED) goto fail;
    bool empty = cold_empty(view);
    if (munmap(view, SOURCE_BYTES) || !empty) goto fail;
    *inode = after.st_ino;
    return fd;
fail:
    close(fd);
    return -1;
}

static bool cold_start(cold_pair *p, int original, int alternate) {
    uint64_t a, b;
    p->primary = cold_view(original, SOURCE_START, &a);
    if (p->primary < 0) return false;
    p->plain = cold_view(alternate, 0, &b);
    if (p->plain < 0 || a == b) {
        close(p->primary);
        if (p->plain >= 0) close(p->plain);
        return false;
    }
#if LIE_ROW_RANDOM_ACCESS
    (void)posix_fadvise(p->primary, 0, 0, POSIX_FADV_RANDOM);
#endif
    p->opened = true;
    fprintf(stderr, "G01_EMPTY [%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]\n",
            a, b, (uint64_t)(SOURCE_BYTES / PAGE));
    return true;
}

static int cold_end(cold_pair *p) {
    if (!p->opened) return 0;
    p->opened = false;
    int first = close(p->primary);
    int second = close(p->plain);
    if (first || second) return EIO;
    if (p->count > COLD_MAX) return EOVERFLOW;
    for (size_t i = 0; i < p->count; ++i) {
        const cold_event *e = &p->events[i];
        fprintf(stderr, "G01_COLD [%zu,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]\n",
                i+1, e->rows, e->pp, e->primary, e->plain, e->calls,
                e->submit, e->ready, e->wait, e->collect);
    }
    return 0;
}
