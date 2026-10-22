/* SPDX-License-Identifier: MIT */
/* CPU-only forwarding, range and observation fixtures. No GPU/model work. */
#define _GNU_SOURCE 1
#include "lie/weight_upload.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static unsigned mask_step;
static const char *mode;
static int sentinel;
lie_status lie_weight_upload_open(const lie_weight_upload_region *r, size_t n,
    const lie_weight_upload_operations *o, lie_weight_upload **out, lie_error *e) {
    (void)r; (void)o; (void)e; assert(n == 1); *out = (void *)&sentinel; return LIE_OK;
}
lie_status lie_weight_upload_copy(lie_weight_upload *p, uint32_t shard,
    uint64_t offset, size_t bytes, void *dst, lie_error *e) {
    (void)offset; (void)bytes; (void)dst; (void)e;
    assert(p == (void *)&sentinel && !shard); return LIE_OK;
}
lie_status lie_weight_upload_finish(lie_weight_upload *p, lie_error *e) {
    (void)e; assert(p == (void *)&sentinel); return LIE_OK;
}
lie_status lie_weight_upload_close(lie_weight_upload **p, lie_error *e) {
    (void)e; assert(*p == (void *)&sentinel); *p = NULL; return LIE_OK;
}
int __real_mincore(void *, size_t, unsigned char *);
int __wrap_mincore(void *p, size_t n, unsigned char *v) {
    if (!strcmp(mode, "mincore-error")) { errno = ENOMEM; return -1; }
    if (strcmp(mode, "known-masks")) return __real_mincore(p, n, v);
    assert(n == 32768);
    memset(v, 0, 8);
    if (!mask_step) memset(v, 1, 8);
    else if (mask_step == 1) { memset(v, 1, 4); v[4] = 1; }
    else memset(v, 1, 8);
    ++mask_step; return 0;
}
ssize_t __real_pread(int, void *, size_t, off_t);
ssize_t lie_diag_residency_pread(int fd, void *p, size_t n, off_t at) {
    return __real_pread(fd, p, n, at);
}
lie_status __wrap_lie_weight_upload_open(const lie_weight_upload_region *, size_t, const lie_weight_upload_operations *, lie_weight_upload **, lie_error *);
lie_status __wrap_lie_weight_upload_copy(lie_weight_upload *, uint32_t, uint64_t, size_t, void *, lie_error *);
lie_status __wrap_lie_weight_upload_finish(lie_weight_upload *, lie_error *);
lie_status __wrap_lie_weight_upload_close(lie_weight_upload **, lie_error *);
#define lie_weight_upload_open __wrap_lie_weight_upload_open
#define lie_weight_upload_copy __wrap_lie_weight_upload_copy
#define lie_weight_upload_finish __wrap_lie_weight_upload_finish
#define lie_weight_upload_close __wrap_lie_weight_upload_close
int main(int argc, char **argv) {
    assert(argc == 3); mode = argv[1];
    int fd = open(argv[2], O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    assert(fd >= 0);
    unsigned char data[32768];
    for (size_t i = 0; i < sizeof data; ++i) data[i] = (unsigned char)(i * 13 + 41);
    assert(write(fd, data, sizeof data) == sizeof data);
    assert(setenv("LIE_DIAG_UPLOAD_PLE_OFFSET", !strcmp(mode,"bad-config") ? "wrong" : "16384", 1) == 0);
    assert(setenv("LIE_DIAG_UPLOAD_PLE_BYTES", "16384", 1) == 0);
    if (!strcmp(mode,"disabled")) unsetenv("LIE_DIAG_UPLOAD_RESIDENCY");
    lie_weight_upload_region r = {fd, sizeof data};
    lie_weight_upload *owner = NULL;
    lie_error error = {{0}};
    assert(lie_weight_upload_open(&r, 1, NULL, &owner, &error) == LIE_OK);
    uint64_t at = !strcmp(mode,"overlap") ? 16384 : 0;
    assert(lie_weight_upload_copy(owner, 0, at, 8192, data, &error) == LIE_OK);
    char path[64]; snprintf(path, sizeof path, "/proc/self/fd/%d", fd);
    int direct = open(path, O_RDONLY | O_CLOEXEC | O_DIRECT); assert(direct >= 0);
    void *buffer = NULL; assert(posix_memalign(&buffer, 4096, 8192) == 0);
    errno = ERANGE;
    assert(pread(direct, buffer, 8192, (off_t)at) == 8192 && errno == ERANGE);
    assert(!memcmp(buffer, data + at, 8192));
    errno = E2BIG;
    assert(posix_fadvise(fd, (off_t)at, 8192, POSIX_FADV_NORMAL) == 0 && errno == E2BIG);
    assert(pread(-1, buffer, 1, 0) == -1 && errno == EBADF);
    errno = ERANGE;
    assert(posix_fadvise(-1, 0, 0, POSIX_FADV_DONTNEED) == EBADF && errno == ERANGE);
    assert(lie_weight_upload_finish(owner, &error) == LIE_OK);
    assert(lie_weight_upload_close(&owner, &error) == LIE_OK && !owner);
    assert(close(direct) == 0 && close(fd) == 0); free(buffer);
    puts("{\"passed\":true,\"GPU_used\":false}");
    return 0;
}
