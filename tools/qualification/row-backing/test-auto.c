/* SPDX-License-Identifier: MIT */
/* CPU ownership/selection fixture. Synthetic sparse metadata and a stub cache
 * backend do not qualify original weights, inference or model performance. */
#define _GNU_SOURCE
#include "lie/qwen_row_backing.h"
#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define BYTES (UINT64_C(320001536) * 320)
static const char *mode;
static unsigned maps, opens;
static int source = -1, backing = -1;
static bool tracing, close_fault;
static char *fixture_base;
char *__real_getenv(const char *);
char *__wrap_getenv(const char *name) {
    /* Inject configuration reads only; do not modify HOME or other process
     * environment used by sanitizers, build tools or the parent session. */
    if (tracing && !strcmp(name, "HOME")) return fixture_base;
    if (tracing && !strcmp(name, "XDG_CACHE_HOME")) {
        if (!strcmp(mode, "home")) return NULL;
        if (!strcmp(mode, "relative-base")) return (char *)"relative";
        return fixture_base;
    }
    return __real_getenv(name);
}
static uint64_t now_ns(void) {
    struct timespec t; assert(!clock_gettime(CLOCK_MONOTONIC, &t));
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}
int __real_close(int);
int __wrap_close(int fd) {
    int rc = __real_close(fd);
    if (tracing && !close_fault && !rc &&
        ((!strcmp(mode, "directory-close") && !opens) ||
         (!strcmp(mode, "final-close") && opens))) {
        close_fault = true; errno = EIO; return -1;
    }
    return rc;
}
int __wrap_ioctl(int fd, unsigned long request, ...) {
    assert(tracing && fd == source && request == FS_IOC_FIEMAP);
    va_list args; va_start(args, request); struct fiemap *map = va_arg(args, void *); va_end(args);
    assert(map->fm_extent_count == 64 && map->fm_flags == 0);
    ++maps;
    if (!strcmp(mode, "map-error")) { errno = EOPNOTSUPP; return -1; }
    map->fm_mapped_extents = 1;
    map->fm_extents[0] = (struct fiemap_extent){.fe_logical = map->fm_start,
        .fe_length = map->fm_length, .fe_physical = 4096,
        .fe_flags = FIEMAP_EXTENT_LAST | FIEMAP_EXTENT_ENCODED};
    if (!strcmp(mode, "unencoded")) map->fm_extents[0].fe_flags = FIEMAP_EXTENT_LAST;
    if (!strcmp(mode, "later-extent") && maps == 1) {
        map->fm_extents[0].fe_flags = 0; map->fm_extents[0].fe_length = 4096;
    }
    return 0;
}
lie_backing_status __wrap_lie_backing_open(const lie_backing_options *o, lie_backing_result *out) {
    assert(tracing && o->source_fd == source && o->offset == 4096 &&
        o->length == BYTES && o->maximum_bytes == BYTES && o->minimum_free_bytes == (UINT64_C(8) << 30) &&
        o->allow_create && out->descriptor == -1);
    struct stat st; assert(!fstat(o->directory_fd, &st) && S_ISDIR(st.st_mode) &&
        st.st_uid == geteuid() && (st.st_mode & 0777) == 0700);
    uint64_t n = now_ns(); assert(o->deadline_ns > n && o->deadline_ns - n <= UINT64_C(900000000000));
    ++opens;
    if (!strcmp(mode, "cache-busy")) return LIE_BACKING_BUSY;
    if (!strcmp(mode, "cache-limit")) return LIE_BACKING_LIMIT;
    if (!strcmp(mode, "cache-stale")) return LIE_BACKING_STALE;
    if (!strcmp(mode, "cache-io")) return LIE_BACKING_IO;
    if (!strcmp(mode, "cache-deadline")) return LIE_BACKING_DEADLINE;
    int fd = fcntl(backing, F_DUPFD_CLOEXEC, 3); assert(fd >= 0);
    *out = (lie_backing_result){.descriptor = fd, .reused = !strcmp(mode, "reuse"), .bytes = BYTES};
    return LIE_BACKING_OK;
}
static unsigned fd_count(void) {
    DIR *d = opendir("/proc/self/fd"); assert(d); unsigned n = 0;
    while (readdir(d)) ++n;
    assert(!closedir(d)); return n;
}
static void cleanup(int root) {
    DIR *d = fdopendir(openat(root, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC)); assert(d);
    struct dirent *entry;
    while ((entry = readdir(d))) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
        struct stat s; assert(!fstatat(root, entry->d_name, &s, AT_SYMLINK_NOFOLLOW));
        if (S_ISDIR(s.st_mode)) {
            int child = openat(root, entry->d_name, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
            assert(child >= 0); cleanup(child); assert(!close(child));
            assert(!unlinkat(root, entry->d_name, AT_REMOVEDIR));
        } else assert(!unlinkat(root, entry->d_name, 0));
    }
    assert(!closedir(d));
}
int main(int argc, char **argv) {
    assert(argc == 2); mode = argv[1];
    unsigned baseline = fd_count();
    char temporary[] = "row-auto-test-XXXXXX"; assert(mkdtemp(temporary));
    char *path = realpath(temporary, NULL); assert(path);
    int root = open(path, O_RDONLY | O_DIRECTORY | O_CLOEXEC); assert(root >= 0);
    int writer = openat(root, "source", O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600); assert(writer >= 0);
    /* A metadata-only sparse source: no model data are read or allocated. */
    assert(!ftruncate(writer, (off_t)(4096 + BYTES)));
    assert(!close(writer));
    source = openat(root, "source", O_RDONLY | O_CLOEXEC); assert(source >= 0);
    int b = openat(root, "mock-backing", O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    assert(b >= 0 && write(b, "exact", 5) == 5 && !close(b));
    backing = openat(root, "mock-backing", O_RDONLY | O_CLOEXEC); assert(backing >= 0);
    struct stat s; assert(!fstat(source, &s) && s.st_blocks == 0);
    fixture_base = path;
    lie_row_reader_options options = {.abi_version = LIE_ROW_READER_ABI,
        .struct_bytes = sizeof(options), .descriptor = source, .offset = 4096,
        .rows = 320001536, .elements = 160, .encoding = LIE_WEIGHT_ENCODING_BF16,
        .io = LIE_ROW_BUFFERED};
    const char *architecture = "gfx1151";
    lie_backing_status expected = LIE_BACKING_OK;
    if (!strcmp(mode, "suffix")) architecture = "gfx1151:sramecc-";
    else if (!strcmp(mode, "unknown-target")) { architecture = "gfx11510"; expected = LIE_BACKING_UNAVAILABLE; }
    else if (!strcmp(mode, "wrong-format")) { options.encoding = LIE_WEIGHT_ENCODING_IQ4_NL; expected = LIE_BACKING_UNAVAILABLE; }
    else if (!strcmp(mode, "wrong-rows")) { --options.rows; expected = LIE_BACKING_UNAVAILABLE; }
    else if (!strcmp(mode, "wrong-width")) { --options.elements; expected = LIE_BACKING_UNAVAILABLE; }
    else if (!strcmp(mode, "direct")) { options.io = LIE_ROW_DIRECT_REQUIRED; expected = LIE_BACKING_UNAVAILABLE; }
    else if (!strcmp(mode, "bad-abi")) { ++options.abi_version; expected = LIE_BACKING_UNAVAILABLE; }
    else if (!strcmp(mode, "unencoded") || !strcmp(mode, "map-error")) expected = LIE_BACKING_UNAVAILABLE;
    else if (!strcmp(mode, "relative-base")) expected = LIE_BACKING_UNAVAILABLE;
    else if (!strcmp(mode, "unsafe-directory")) { assert(!mkdirat(root, "synapse-lie", 0755)); expected = LIE_BACKING_UNAVAILABLE; }
    else if (!strcmp(mode, "symlink-directory")) { assert(!symlinkat(path, root, "synapse-lie")); expected = LIE_BACKING_UNAVAILABLE; }
    else if (!strcmp(mode, "cache-busy")) expected = LIE_BACKING_BUSY;
    else if (!strcmp(mode, "cache-limit")) expected = LIE_BACKING_LIMIT;
    else if (!strcmp(mode, "cache-stale")) expected = LIE_BACKING_STALE;
    else if (!strcmp(mode, "cache-io") || !strcmp(mode, "directory-close") || !strcmp(mode, "final-close")) expected = LIE_BACKING_IO;
    else if (!strcmp(mode, "cache-deadline")) expected = LIE_BACKING_DEADLINE;
    lie_backing_result result; memset(&result, 0xa5, sizeof(result)); result.descriptor = -1;
    if (!strcmp(mode, "occupied-result")) { result.descriptor = source; expected = LIE_BACKING_INVALID; }
    lie_backing_result before = result;
    tracing = true;
    assert(lie_qwen_row_backing_open(&options, architecture, &result) == expected);
    tracing = false;
    if (expected == LIE_BACKING_OK) {
        char text[5]; assert(result.bytes == BYTES && pread(result.descriptor, text, 5, 0) == 5 && !memcmp(text, "exact", 5));
        assert(result.reused == !strcmp(mode, "reuse"));
        assert(!fstat(result.descriptor, &s) && S_ISREG(s.st_mode));
        assert((fcntl(result.descriptor, F_GETFL) & O_ACCMODE) == O_RDONLY);
        assert(lie_backing_close(&result) == LIE_BACKING_OK && result.descriptor == -1);
        assert(opens == 1);
    } else assert(!memcmp(&before, &result, sizeof(result)));
    if (!strcmp(mode, "unencoded") || !strcmp(mode, "map-error")) assert(maps == 1 && !opens);
    if (!strcmp(mode, "later-extent")) assert(maps == 2 && opens == 1);
    if (expected == LIE_BACKING_UNAVAILABLE) assert(!opens);
    if (!strcmp(mode, "directory-close") || !strcmp(mode, "final-close")) assert(close_fault);
    assert(!close(source) && !close(backing)); cleanup(root); assert(!close(root));
    assert(!rmdir(path)); free(path); assert(fd_count() == baseline);
    return 0;
}
