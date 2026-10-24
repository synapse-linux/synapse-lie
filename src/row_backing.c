/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "lie/row_backing.h"
#include "artifact_sha256.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

enum { ID_WORDS = 7, RECEIPT_BYTES = 256, BLOCK = 1024 * 1024, EXTENTS = 64 };
#define EXTENT_SCRATCH (sizeof(struct fiemap) + EXTENTS * sizeof(struct fiemap_extent))
typedef struct { uint64_t word[ID_WORDS]; } identity;
static atomic_uint_fast64_t serial = 1;
static void retire(int *fd, lie_backing_status *rc) {
    if (*fd < 0) return;
    int number = *fd; *fd = -1;
    if (close(number)) *rc = LIE_BACKING_IO;
}
static uint64_t now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) || t.tv_sec < 0 ||
        (uint64_t)t.tv_sec > (UINT64_MAX - (uint64_t)t.tv_nsec) / 1000000000)
        return 0;
    return (uint64_t)t.tv_sec * 1000000000 + (uint64_t)t.tv_nsec;
}
static bool in_time(const lie_backing_options *o) {
    uint64_t n = now_ns();
    return n && n < o->deadline_ns;
}
static bool identify(int fd, identity *id, struct stat *retained) {
    struct stat s;
    if (fstat(fd, &s) || !S_ISREG(s.st_mode) || s.st_size < 0 ||
        s.st_mtim.tv_sec < 0 || s.st_ctim.tv_sec < 0) return false;
    *id = (identity){{(uint64_t)s.st_dev, (uint64_t)s.st_ino, (uint64_t)s.st_size,
        (uint64_t)s.st_mtim.tv_sec, (uint64_t)s.st_mtim.tv_nsec,
        (uint64_t)s.st_ctim.tv_sec, (uint64_t)s.st_ctim.tv_nsec}};
    if (retained) *retained = s;
    return true;
}
static bool unchanged(int fd, const identity *expected) {
    identity current;
    return identify(fd, &current, NULL) && !memcmp(&current, expected, sizeof(current));
}
static bool private_directory(int fd) {
    struct stat s;
    return !fstat(fd, &s) && S_ISDIR(s.st_mode) && s.st_uid == geteuid() &&
        !(s.st_mode & 0077);
}
static void put64(unsigned char *p, uint64_t v) {
    for (unsigned i = 0; i < 8; ++i) p[i] = (unsigned char)(v >> (8 * i));
}
static void key_for(const identity *id, const lie_backing_options *o, char name[70]) {
    unsigned char bytes[72];
    for (unsigned i = 0; i < ID_WORDS; ++i) put64(bytes + 8 * i, id->word[i]);
    put64(bytes + 56, o->offset); put64(bytes + 64, o->length);
    lie_artifact_sha256 hash; lie_artifact_sha256_init(&hash);
    lie_artifact_sha256_update(&hash, "LIE-ROWS-1", 10);
    lie_artifact_sha256_update(&hash, bytes, sizeof(bytes));
    memcpy(name, "rows-", 5); lie_artifact_sha256_finish(&hash, name + 5);
}
static void make_receipt(const identity *source, const identity *data,
                         const lie_backing_options *o, unsigned char *bytes) {
    memset(bytes, 0, RECEIPT_BYTES);
    memcpy(bytes, "LIE-ROWS-1", 10);
    for (unsigned i = 0; i < ID_WORDS; ++i) {
        put64(bytes + 16 + 8 * i, source->word[i]);
        put64(bytes + 72 + 8 * i, data->word[i]);
    }
    put64(bytes + 128, o->offset); put64(bytes + 136, o->length);
    lie_artifact_sha256 hash; lie_artifact_sha256_init(&hash);
    lie_artifact_sha256_update(&hash, bytes, 184);
    lie_artifact_sha256_finish(&hash, (char *)bytes + 184);
}
static bool read_all(int fd, void *dst, size_t n, uint64_t offset) {
    unsigned char *p = dst;
    while (n) {
        ssize_t got = pread(fd, p, n, (off_t)offset);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        p += got; n -= (size_t)got; offset += (uint64_t)got;
    }
    return true;
}
static bool write_all(int fd, const void *src, size_t n, uint64_t offset) {
    const unsigned char *p = src;
    while (n) {
        ssize_t written = pwrite(fd, p, n, (off_t)offset);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return false;
        p += written; n -= (size_t)written; offset += (uint64_t)written;
    }
    return true;
}
static bool unencoded(int fd, uint64_t bytes, const lie_backing_options *o) {
    const size_t n = EXTENT_SCRATCH;
    struct fiemap *map = calloc(1, n);
    if (!map) return false;
    uint64_t position = 0; bool valid = true;
    while (position < bytes && valid) {
        if (!in_time(o)) { valid = false; break; }
        memset(map, 0, n); map->fm_start = position; map->fm_length = bytes - position;
        map->fm_flags = FIEMAP_FLAG_SYNC; map->fm_extent_count = EXTENTS;
        if (ioctl(fd, FS_IOC_FIEMAP, map) || !map->fm_mapped_extents ||
            map->fm_mapped_extents > EXTENTS) { valid = false; break; }
        for (unsigned i = 0; i < map->fm_mapped_extents; ++i) {
            const struct fiemap_extent *e = map->fm_extents + i;
            if (e->fe_logical != position || !e->fe_physical || !e->fe_length ||
                e->fe_length > UINT64_MAX - position ||
                e->fe_flags & ~(FIEMAP_EXTENT_LAST | FIEMAP_EXTENT_MERGED | FIEMAP_EXTENT_SHARED)) {
                valid = false; break;
            }
            position += e->fe_length;
        }
    }
    free(map);
    return valid && position >= bytes && position - bytes < 4096;
}
static bool sealed(int fd, uint64_t bytes, identity *id) {
    struct stat s; int flags = fcntl(fd, F_GETFL);
    return flags >= 0 && (flags & O_ACCMODE) == O_RDONLY && identify(fd, id, &s) &&
        s.st_uid == geteuid() && !(s.st_mode & 0222) && s.st_nlink == 1 &&
        id->word[2] == bytes;
}
static lie_backing_status reuse(const lie_backing_options *o, const identity *source,
                                const char *name, lie_backing_result *out) {
    int dir = openat(o->directory_fd, name, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (dir < 0) return errno == ENOENT ? LIE_BACKING_UNAVAILABLE : LIE_BACKING_STALE;
    int data = -1, record = -1; lie_backing_status rc = LIE_BACKING_STALE;
    lie_backing_result ready = {.descriptor = -1};
    unsigned char actual[RECEIPT_BYTES], expected[RECEIPT_BYTES]; identity d, r;
    if (!private_directory(dir)) goto done;
    data = openat(dir, "data", O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    record = openat(dir, "receipt", O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (data < 0 || record < 0 || !sealed(data, o->length, &d) ||
        (d.word[0] == source->word[0] && d.word[1] == source->word[1]) ||
        !sealed(record, RECEIPT_BYTES, &r) || !read_all(record, actual, sizeof(actual), 0)) goto done;
    make_receipt(source, &d, o, expected);
    if (memcmp(actual, expected, sizeof(actual)) || !unchanged(o->source_fd, source)) goto done;
    if (!in_time(o)) { rc = LIE_BACKING_DEADLINE; goto done; }
    ready = (lie_backing_result){.descriptor = data, .bytes = o->length, .reused = true};
    data = -1; rc = LIE_BACKING_OK;
done:
    retire(&data, &rc); retire(&record, &rc); retire(&dir, &rc);
    if (rc == LIE_BACKING_OK) *out = ready;
    else retire(&ready.descriptor, &rc);
    return rc;
}
static bool no_compression(int fd) {
    unsigned long flags = 0;
    if (ioctl(fd, FS_IOC_GETFLAGS, &flags) || flags & FS_NOCOW_FL) return false;
    unsigned long expected = (flags | FS_NOCOMP_FL) & ~FS_COMPR_FL;
    return !ioctl(fd, FS_IOC_SETFLAGS, &expected) &&
        !ioctl(fd, FS_IOC_GETFLAGS, &flags) && flags == expected;
}
static lie_backing_status create(const lie_backing_options *o, const identity *source,
                                 const char *name, lie_backing_result *out) {
    struct statvfs fs;
    if (fstatvfs(o->directory_fd, &fs) || !fs.f_frsize) return LIE_BACKING_IO;
    uint64_t blocks = (o->length + o->minimum_free_bytes) / fs.f_frsize;
    if ((o->length + o->minimum_free_bytes) % fs.f_frsize) ++blocks;
    if (fs.f_bavail < blocks) return LIE_BACKING_LIMIT;
    uint64_t seq = atomic_fetch_add_explicit(&serial, 1, memory_order_relaxed);
    char temporary[128];
    int n = snprintf(temporary, sizeof(temporary), ".%s-%ld-%" PRIu64, name, (long)getpid(), seq);
    if (n < 0 || (size_t)n >= sizeof(temporary)) return LIE_BACKING_INVALID;
    if (mkdirat(o->directory_fd, temporary, 0700)) return LIE_BACKING_IO;
    int dir = openat(o->directory_fd, temporary, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    int data = -1, record = -1, sealed_fd = -1;
    unsigned char *buffer = NULL;
    lie_backing_status rc = LIE_BACKING_IO;
    lie_backing_result ready = {.descriptor = -1};
    uint64_t copied_ns = 0, verified_ns = 0;
    if (dir < 0 || !private_directory(dir)) goto done;
    data = openat(dir, "data", O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (data < 0) goto done;
    if (!no_compression(data)) { rc = LIE_BACKING_UNAVAILABLE; goto done; }
    buffer = malloc(2 * BLOCK);
    if (!buffer) { rc = LIE_BACKING_LIMIT; goto done; }
    uint64_t start = now_ns();
    for (uint64_t pos = 0; pos < o->length;) {
        if (!in_time(o)) { rc = LIE_BACKING_DEADLINE; goto done; }
        size_t bytes = o->length - pos < BLOCK ? (size_t)(o->length - pos) : BLOCK;
        if (!read_all(o->source_fd, buffer, bytes, o->offset + pos) ||
            !write_all(data, buffer, bytes, pos)) goto done;
        pos += bytes;
        if (!(pos % (64 * (uint64_t)BLOCK)) || pos == o->length) {
            if (fsync(data)) goto done;
            (void)posix_fadvise(data, 0, (off_t)pos, POSIX_FADV_DONTNEED);
        }
    }
    copied_ns = now_ns() - start;
    if (!unchanged(o->source_fd, source)) { rc = LIE_BACKING_STALE; goto done; }
    start = now_ns();
    for (uint64_t pos = 0; pos < o->length;) {
        if (!in_time(o)) { rc = LIE_BACKING_DEADLINE; goto done; }
        size_t bytes = o->length - pos < BLOCK ? (size_t)(o->length - pos) : BLOCK;
        if (!read_all(o->source_fd, buffer, bytes, o->offset + pos) ||
            !read_all(data, buffer + BLOCK, bytes, pos)) goto done;
        if (memcmp(buffer, buffer + BLOCK, bytes)) { rc = LIE_BACKING_STALE; goto done; }
        pos += bytes;
        if (!(pos % (64 * (uint64_t)BLOCK)) || pos == o->length)
            (void)posix_fadvise(data, 0, (off_t)pos, POSIX_FADV_DONTNEED);
    }
    verified_ns = now_ns() - start;
    if (!unchanged(o->source_fd, source)) { rc = LIE_BACKING_STALE; goto done; }
    if (!unencoded(data, o->length, o)) {
        rc = in_time(o) ? LIE_BACKING_UNAVAILABLE : LIE_BACKING_DEADLINE; goto done;
    }
    if (fchmod(data, 0400) || fsync(data)) goto done;
    identity backing;
    if (!identify(data, &backing, NULL)) goto done;
    unsigned char receipt[RECEIPT_BYTES]; make_receipt(source, &backing, o, receipt);
    record = openat(dir, "receipt", O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (record < 0 || !write_all(record, receipt, sizeof(receipt), 0) ||
        fchmod(record, 0400) || fsync(record)) goto done;
    int close_data = data; data = -1;
    if (close(close_data)) goto done;
    int close_record = record; record = -1;
    if (close(close_record)) goto done;
    if (fsync(dir) || !unchanged(o->source_fd, source)) goto done;
    if (!in_time(o)) { rc = LIE_BACKING_DEADLINE; goto done; }
    sealed_fd = openat(dir, "data", O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    identity final;
    if (sealed_fd < 0 || !sealed(sealed_fd, o->length, &final) ||
        memcmp(&backing, &final, sizeof(final))) goto done;
    /* Publish both files in one no-replace namespace transition. The backing
     * inode's identity does not change when its parent directory is renamed. */
    if (renameat2(o->directory_fd, temporary, o->directory_fd, name, RENAME_NOREPLACE)) goto done;
    temporary[0] = 0;
    if (fsync(o->directory_fd)) goto done;
    ready = (lie_backing_result){.descriptor = sealed_fd, .bytes = o->length,
        .copy_ns = copied_ns, .verify_ns = verified_ns, .scratch_bytes = 2 * BLOCK + EXTENT_SCRATCH};
    sealed_fd = -1; rc = LIE_BACKING_OK;
done:
    free(buffer);
    retire(&sealed_fd, &rc); retire(&record, &rc); retire(&data, &rc);
    if (dir >= 0) {
        if (temporary[0]) { (void)unlinkat(dir, "receipt", 0); (void)unlinkat(dir, "data", 0); }
        retire(&dir, &rc);
    }
    if (temporary[0]) (void)unlinkat(o->directory_fd, temporary, AT_REMOVEDIR);
    if (rc == LIE_BACKING_OK) *out = ready;
    else retire(&ready.descriptor, &rc);
    return rc;
}
lie_backing_status lie_backing_open(const lie_backing_options *o, lie_backing_result *out) {
    identity source;
    int flags;
    if (!o || !out || out->descriptor >= 0 || o->source_fd < 0 || o->directory_fd < 0 || !o->length ||
        o->offset > INT64_MAX || o->length > (uint64_t)INT64_MAX - o->offset ||
        o->minimum_free_bytes > UINT64_MAX - o->length || !o->deadline_ns ||
        !private_directory(o->directory_fd) ||
        (flags = fcntl(o->source_fd, F_GETFL)) < 0 || (flags & O_ACCMODE) != O_RDONLY ||
        !identify(o->source_fd, &source, NULL) || o->offset > source.word[2] ||
        o->length > source.word[2] - o->offset) return LIE_BACKING_INVALID;
    if (o->length > o->maximum_bytes) return LIE_BACKING_LIMIT;
    if (!in_time(o)) return LIE_BACKING_DEADLINE;
    char name[70]; key_for(&source, o, name);
    lie_backing_result ready = {.descriptor = -1};
    lie_backing_status rc = reuse(o, &source, name, &ready);
    if (rc != LIE_BACKING_UNAVAILABLE || !o->allow_create) {
        if (rc == LIE_BACKING_OK) *out = ready;
        return rc;
    }
    char lock_name[80]; snprintf(lock_name, sizeof(lock_name), "%s.lock", name);
    int lock = openat(o->directory_fd, lock_name, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (lock < 0) return LIE_BACKING_IO;
    struct stat st;
    if (fstat(lock, &st) || !S_ISREG(st.st_mode) || st.st_uid != geteuid() ||
        st.st_mode & 0077 || st.st_nlink != 1 || st.st_size) rc = LIE_BACKING_STALE;
    else if (flock(lock, LOCK_EX | LOCK_NB)) rc = errno == EWOULDBLOCK ? LIE_BACKING_BUSY : LIE_BACKING_IO;
    else {
        rc = reuse(o, &source, name, &ready);
        if (rc == LIE_BACKING_UNAVAILABLE) rc = create(o, &source, name, &ready);
    }
    /* Keep the small named lock inode: removing it would let another builder
     * lock a different inode while the first one is still owned. */
    retire(&lock, &rc);
    if (rc == LIE_BACKING_OK) *out = ready;
    else retire(&ready.descriptor, &rc);
    return rc;
}
lie_backing_status lie_backing_close(lie_backing_result *r) {
    if (!r) return LIE_BACKING_INVALID;
    if (r->descriptor < 0) return LIE_BACKING_OK;
    int fd = r->descriptor; r->descriptor = -1;
    return close(fd) ? LIE_BACKING_IO : LIE_BACKING_OK;
}
