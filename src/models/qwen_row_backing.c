/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "lie/qwen_row_backing.h"
#include <errno.h>
#include <fcntl.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* Storage preparation only; no change to the reader pool, cache, encoding,
 * index order or inference. Keep this target admission narrower than a generic
 * "large model" guess. The original reader and numerical path stay shared. */
enum { ELEMENTS = 160, EXTENTS = 64 };
#define TABLE_ROWS UINT64_C(320001536)
#define TABLE_BYTES (TABLE_ROWS * ELEMENTS * 2)

static bool target(const lie_row_reader_options *o, const char *arch) {
    return o && o->abi_version == LIE_ROW_READER_ABI && o->struct_bytes == sizeof(*o) &&
        o->encoding == LIE_WEIGHT_ENCODING_BF16 && o->elements == ELEMENTS &&
        o->rows == TABLE_ROWS && o->io == LIE_ROW_BUFFERED && arch &&
        !strncmp(arch, "gfx1151", 7) && (arch[7] == '\0' || arch[7] == ':');
}

/* FIEMAP reads extent metadata, not model bytes. Detect the actual source
 * representation, not the current inode compression flag or st_blocks. */
static bool encoded_source(const lie_row_reader_options *o) {
    struct stat s;
    int mode = fcntl(o->descriptor, F_GETFL);
    if (mode < 0 || (mode & O_ACCMODE) != O_RDONLY || fstat(o->descriptor, &s) ||
        !S_ISREG(s.st_mode) || s.st_size < 0 || o->offset > (uint64_t)s.st_size ||
        TABLE_BYTES > (uint64_t)s.st_size - o->offset) return false;
    size_t bytes = sizeof(struct fiemap) + EXTENTS * sizeof(struct fiemap_extent);
    struct fiemap *map = calloc(1, bytes);
    if (!map) return false;
    uint64_t pos = o->offset, end = pos + TABLE_BYTES;
    bool found = false;
    while (pos < end) {
        memset(map, 0, bytes);
        map->fm_start = pos; map->fm_length = end - pos; map->fm_extent_count = EXTENTS;
        if (ioctl(o->descriptor, FS_IOC_FIEMAP, map) || !map->fm_mapped_extents ||
            map->fm_mapped_extents > EXTENTS) break;
        uint64_t next = pos;
        for (unsigned i = 0; i < map->fm_mapped_extents; ++i) {
            const struct fiemap_extent *e = map->fm_extents + i;
            if (!e->fe_length || e->fe_length > UINT64_MAX - e->fe_logical) goto done;
            uint64_t limit = e->fe_logical + e->fe_length;
            if (e->fe_logical < end && limit > o->offset &&
                e->fe_flags & FIEMAP_EXTENT_ENCODED) { found = true; goto done; }
            if (limit > next) next = limit;
        }
        if (next <= pos) break;
        pos = next;
    }
done:
    free(map);
    return found;
}

static bool owned_directory(int fd, bool private) {
    struct stat s;
    return !fstat(fd, &s) && S_ISDIR(s.st_mode) && s.st_uid == geteuid() &&
        !(s.st_mode & (private ? 0077 : 0022));
}
static int child_directory(int parent, const char *name, bool private, lie_backing_status *status) {
    if (mkdirat(parent, name, 0700) && errno != EEXIST) return -1;
    int fd = openat(parent, name, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (fd >= 0 && !owned_directory(fd, private)) {
        if (close(fd)) *status = LIE_BACKING_IO;
        fd = -1;
    }
    return fd;
}
static int cache_directory(lie_backing_status *status) {
    *status = LIE_BACKING_UNAVAILABLE;
    if (getuid() != geteuid() || getgid() != getegid()) return -1;
    const char *base = getenv("XDG_CACHE_HOME");
    bool home = !base || !*base;
    if (home) base = getenv("HOME");
    if (!base || base[0] != '/' || strlen(base) > 4095) return -1;
    int fd = open(base, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return -1;
    if (!owned_directory(fd, false)) {
        if (close(fd)) *status = LIE_BACKING_IO;
        return -1;
    }
    const char *names[] = {".cache", "synapse-lie", "encoded-rows-v1"};
    for (unsigned i = home ? 0 : 1; i < 3 && fd >= 0; ++i) {
        int next = child_directory(fd, names[i], i != 0, status);
        int closed = close(fd);
        if (closed) {
            *status = LIE_BACKING_IO;
            if (next >= 0) (void)close(next);
            return -1;
        }
        fd = next;
    }
    return fd;
}

lie_backing_status lie_qwen_row_backing_open(const lie_row_reader_options *o,
    const char *architecture, lie_backing_result *out) {
    if (!out || out->descriptor >= 0) return LIE_BACKING_INVALID;
    if (!target(o, architecture) || !encoded_source(o)) return LIE_BACKING_UNAVAILABLE;
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) || now.tv_sec < 0 ||
        (uint64_t)now.tv_sec > UINT64_MAX / UINT64_C(1000000000) - 901)
        return LIE_BACKING_IO;
    lie_backing_status directory_status;
    int directory = cache_directory(&directory_status);
    if (directory < 0) return directory_status;
    lie_backing_options request = {.source_fd = o->descriptor, .directory_fd = directory,
        .offset = o->offset, .length = TABLE_BYTES, .maximum_bytes = TABLE_BYTES,
        .minimum_free_bytes = UINT64_C(8) << 30,
        .deadline_ns = ((uint64_t)now.tv_sec + 900) * UINT64_C(1000000000) +
                       (uint64_t)now.tv_nsec,
        .allow_create = true};
    lie_backing_result ready = {.descriptor = -1};
    lie_backing_status rc = lie_backing_open(&request, &ready);
    if (close(directory)) rc = LIE_BACKING_IO;
    if (rc == LIE_BACKING_OK) *out = ready;
    else if (lie_backing_close(&ready) != LIE_BACKING_OK) rc = LIE_BACKING_IO;
    return rc;
}
