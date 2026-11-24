/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "lie/row_backing.h"
#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { BYTES = 2 * 1024 * 1024 + 638, OFFSET = 1067 };
static const char *mode;
static int source = -1, source_writer = -1;
static size_t source_read_bytes, all_read_bytes, write_bytes;
static bool fault, tracing, reusing;
static uint64_t deadline;
ssize_t __real_pread(int, void *, size_t, off_t);
ssize_t __real_pwrite(int, const void *, size_t, off_t);
int __real_clock_gettime(clockid_t, struct timespec *);
int __real_close(int);
int __wrap_close(int fd) {
    int rc = __real_close(fd);
    if (tracing && !fault && !rc && (!strcmp(mode, "close-fail") ||
        (reusing && !strcmp(mode, "reuse-close-fail")))) {
        fault = true; errno = EIO; return -1;
    }
    return rc;
}

ssize_t __wrap_pread(int fd, void *p, size_t n, off_t at) {
    if (tracing && !fault && fd == source) {
        if (!strcmp(mode, "read-eof")) { fault = true; return 0; }
        if (!strcmp(mode, "read-eintr")) { fault = true; errno = EINTR; return -1; }
    }
    if (tracing && !strcmp(mode, "short-io") && n > 1021) n = 1021;
    ssize_t got = __real_pread(fd, p, n, at);
    if (tracing && got > 0) {
        all_read_bytes += (size_t)got;
        if (fd == source) source_read_bytes += (size_t)got;
    }
    return got;
}
ssize_t __wrap_pwrite(int fd, const void *p, size_t n, off_t at) {
    if (tracing && !fault) {
        if (!strcmp(mode, "write-zero")) { fault = true; return 0; }
        if (!strcmp(mode, "write-eintr")) { fault = true; errno = EINTR; return -1; }
        if (!strcmp(mode, "corrupt-copy")) {
            unsigned char byte = ((const unsigned char *)p)[0] ^ 0x40;
            fault = true;
            assert(__real_pwrite(fd, &byte, 1, at) == 1);
            ssize_t rest = __real_pwrite(fd, (const unsigned char *)p + 1, n - 1, at + 1);
            return rest < 0 ? rest : rest + 1;
        }
        if (!strcmp(mode, "mutating-source")) {
            unsigned char byte = 0xff; fault = true;
            assert(__real_pwrite(source_writer, &byte, 1, OFFSET + BYTES - 1) == 1);
        }
    }
    if (tracing && !strcmp(mode, "short-io") && n > 1021) n = 1021;
    ssize_t wrote = __real_pwrite(fd, p, n, at);
    if (tracing && wrote > 0) write_bytes += (size_t)wrote;
    return wrote;
}
int __wrap_clock_gettime(clockid_t clock, struct timespec *t) {
    if (tracing && clock == CLOCK_MONOTONIC &&
        !strcmp(mode, "deadline-mid-copy") && source_read_bytes >= 1024 * 1024) {
        *t = (struct timespec){.tv_sec = (time_t)(deadline / 1000000000 + 1)};
        fault = true; return 0;
    }
    return __real_clock_gettime(clock, t);
}
static uint64_t now_ns(void) {
    struct timespec t; assert(!clock_gettime(CLOCK_MONOTONIC, &t));
    return (uint64_t)t.tv_sec * 1000000000 + (uint64_t)t.tv_nsec;
}
static size_t published(int directory, char name[80]) {
    DIR *d = fdopendir(openat(directory, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    assert(d); struct dirent *e; size_t count = 0;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') {
            assert(!strcmp(e->d_name, ".") || !strcmp(e->d_name, ".."));
            continue;
        }
        struct stat s; assert(!fstatat(directory, e->d_name, &s, AT_SYMLINK_NOFOLLOW));
        if (S_ISDIR(s.st_mode)) {
            assert(strlen(e->d_name) == 69 && !strncmp(e->d_name, "rows-", 5));
            if (name) strcpy(name, e->d_name);
            ++count;
        } else assert(S_ISREG(s.st_mode) && strstr(e->d_name, ".lock"));
    }
    closedir(d); return count;
}
static void remove_entry(int directory, const char *name) {
    int d = openat(directory, name, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    assert(d >= 0);
    assert(!unlinkat(d, "data", 0) || errno == ENOENT);
    assert(!unlinkat(d, "receipt", 0) || errno == ENOENT);
    assert(!close(d)); assert(!unlinkat(directory, name, AT_REMOVEDIR));
}
static void cleanup(int directory) {
    DIR *d = fdopendir(openat(directory, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    assert(d); struct dirent *e;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        struct stat s; assert(!fstatat(directory, e->d_name, &s, AT_SYMLINK_NOFOLLOW));
        if (S_ISDIR(s.st_mode)) remove_entry(directory, e->d_name);
        else assert(!unlinkat(directory, e->d_name, 0));
    }
    closedir(d);
}
static void exact(int fd, const unsigned char *data) {
    unsigned char *copy = malloc(BYTES); assert(copy);
    assert(pread(fd, copy, BYTES, 0) == BYTES && !memcmp(copy, data, BYTES));
    struct stat st; assert(!fstat(fd, &st) && (st.st_mode & 0777) == 0400);
    assert((fcntl(fd, F_GETFL) & O_ACCMODE) == O_RDONLY);
    free(copy);
}
int main(int argc, char **argv) {
    assert(argc == 2); mode = argv[1];
    /* All files live inside this test-owned directory on the workspace FS. */
    char root[] = "row-cache-test-XXXXXX"; assert(mkdtemp(root));
    int dir = open(root, O_RDONLY | O_DIRECTORY | O_CLOEXEC); assert(dir >= 0);
    assert(!mkdirat(dir, "cache", 0700));
    int cache = openat(dir, "cache", O_RDONLY | O_DIRECTORY | O_CLOEXEC); assert(cache >= 0);
    source_writer = openat(dir, "source", O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    assert(source_writer >= 0);
    unsigned char *payload = malloc(BYTES); assert(payload);
    for (size_t i = 0; i < BYTES; ++i) payload[i] = (unsigned char)(i * 17 + i / 251);
    assert(pwrite(source_writer, payload, BYTES, OFFSET) == BYTES);
    assert(pwrite(source_writer, "tail", 4, OFFSET + BYTES) == 4);
    assert(!fsync(source_writer));
    source = openat(dir, "source", O_RDONLY | O_CLOEXEC); assert(source >= 0);
    deadline = now_ns() + UINT64_C(60000000000);
    lie_backing_options o = {.source_fd = source, .directory_fd = cache,
        .offset = OFFSET, .length = BYTES, .maximum_bytes = BYTES,
        .minimum_free_bytes = 4096, .deadline_ns = deadline, .allow_create = true};
    lie_backing_result result; memset(&result, 0xa5, sizeof(result)); result.descriptor = -1;
    lie_backing_result before = result;
    lie_backing_status expected = LIE_BACKING_OK;
    if (!strcmp(mode, "occupied-result")) { result.descriptor = source; before = result; expected = LIE_BACKING_INVALID; }
    else if (!strcmp(mode, "over-budget")) { --o.maximum_bytes; expected = LIE_BACKING_LIMIT; }
    else if (!strcmp(mode, "disk-floor")) { o.minimum_free_bytes = INT64_MAX; expected = LIE_BACKING_LIMIT; }
    else if (!strcmp(mode, "bad-range")) { ++o.offset; o.length += 4; expected = LIE_BACKING_INVALID; }
    else if (!strcmp(mode, "writable-source")) { o.source_fd = source_writer; expected = LIE_BACKING_INVALID; }
    else if (!strcmp(mode, "nonprivate-directory")) { assert(!fchmod(cache, 0777)); expected = LIE_BACKING_INVALID; }
    else if (!strcmp(mode, "deadline")) { o.deadline_ns = 1; expected = LIE_BACKING_DEADLINE; }
    else if (!strcmp(mode, "lookup-miss")) { o.allow_create = false; expected = LIE_BACKING_UNAVAILABLE; }
    else if (!strcmp(mode, "corrupt-copy") || !strcmp(mode, "mutating-source")) expected = LIE_BACKING_STALE;
    else if (!strcmp(mode, "read-eof") || !strcmp(mode, "write-zero") || !strcmp(mode, "close-fail")) expected = LIE_BACKING_IO;
    else if (!strcmp(mode, "deadline-mid-copy")) expected = LIE_BACKING_DEADLINE;
    tracing = true;
    lie_backing_status actual = lie_backing_open(&o, &result);
    tracing = false;
    if (actual != expected) fprintf(stderr, "%s: got %u expected %u\n", mode, actual, expected);
    assert(actual == expected);
    if (expected != LIE_BACKING_OK) {
        assert(!memcmp(&before, &result, sizeof(result)) && published(cache, NULL) == 0);
        goto done;
    }
    assert(!result.reused && result.bytes == BYTES &&
        result.scratch_bytes >= 2 * 1024 * 1024 && result.scratch_bytes < 2 * 1024 * 1024 + 4096);
    assert(result.copy_ns > 0 && result.verify_ns > 0);
    exact(result.descriptor, payload);
    char name[80]; assert(published(cache, name) == 1);
    int old_fd = result.descriptor;
    assert(lie_backing_close(&result) == LIE_BACKING_OK && result.descriptor == -1);
    assert(fcntl(old_fd, F_GETFL) < 0 && errno == EBADF);
    assert(lie_backing_close(&result) == LIE_BACKING_OK);
    int entry = openat(cache, name, O_RDONLY | O_DIRECTORY | O_CLOEXEC); assert(entry >= 0);
    int held_lock = -1;
    expected = LIE_BACKING_OK;
    if (!strcmp(mode, "reuse-close-fail")) expected = LIE_BACKING_IO;
    else if (!strcmp(mode, "stale-source")) {
        assert(pwrite(source_writer, "X", 1, 0) == 1);
        o.allow_create = false; expected = LIE_BACKING_UNAVAILABLE;
    } else if (!strcmp(mode, "damaged-data") || !strcmp(mode, "damaged-receipt")) {
        const char *f = !strcmp(mode, "damaged-data") ? "data" : "receipt";
        assert(!fchmodat(entry, f, 0600, 0));
        int fd = openat(entry, f, O_RDWR | O_CLOEXEC); assert(fd >= 0);
        assert(pwrite(fd, "X", 1, 0) == 1);
        assert(!fchmod(fd, 0400)); assert(!close(fd));
        expected = LIE_BACKING_STALE;
    } else if (!strcmp(mode, "incomplete")) {
        assert(!unlinkat(entry, "receipt", 0)); expected = LIE_BACKING_STALE;
    } else if (!strcmp(mode, "symlink-data")) {
        assert(!unlinkat(entry, "data", 0));
        assert(!symlinkat("../../source", entry, "data")); expected = LIE_BACKING_STALE;
    } else if (!strcmp(mode, "busy-builder")) {
        remove_entry(cache, name); char lock_name[88]; snprintf(lock_name, sizeof(lock_name), "%s.lock", name);
        held_lock = openat(cache, lock_name, O_RDWR | O_CLOEXEC); assert(held_lock >= 0);
        assert(!flock(held_lock, LOCK_EX | LOCK_NB)); expected = LIE_BACKING_BUSY;
    }
    assert(!close(entry));
    source_read_bytes = all_read_bytes = write_bytes = 0;
    before = result; tracing = true; reusing = true;
    actual = lie_backing_open(&o, &result); tracing = false;
    assert(actual == expected);
    assert(source_read_bytes == 0 && write_bytes == 0);
    if (expected == LIE_BACKING_OK) {
        assert(result.reused && all_read_bytes == 256);
        assert(result.copy_ns == 0 && result.verify_ns == 0 && result.scratch_bytes == 0);
        exact(result.descriptor, payload);
        assert(lie_backing_close(&result) == LIE_BACKING_OK);
    } else assert(!memcmp(&before, &result, sizeof(result)));
    if (held_lock >= 0) assert(!close(held_lock));
done:
    assert(!close(source) && !close(source_writer));
    cleanup(cache); assert(!close(cache));
    assert(!unlinkat(dir, "cache", AT_REMOVEDIR) && !unlinkat(dir, "source", 0));
    assert(!close(dir) && !rmdir(root)); free(payload);
    printf("PASS %s\n", mode);
    return 0;
}
