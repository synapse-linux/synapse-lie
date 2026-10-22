/* SPDX-License-Identifier: MIT */
/* Link-only observation of an owned weight upload. No payload access, cache
 * advice, model writes or GPU operations are introduced by this probe. */
#define _GNU_SOURCE 1
#include "lie/weight_upload.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static struct {
    void *map;
    unsigned char *resident, *previous, *bits;
    size_t pages, bytes, packed;
    uint64_t ple_begin, ple_end;
    dev_t device;
    ino_t inode;
    FILE *log, *bitmap;
    lie_weight_upload *owner;
    unsigned snapshots;
    bool valid, bound;
} probe;
static _Atomic bool uploading;
static _Atomic uint64_t reads, direct_reads, read_bytes, read_ple_overlap;
static _Atomic uint64_t copies, copy_bytes, copy_ple_overlap;
static _Atomic uint64_t advice_calls, dontneed_calls, dontneed_ple_overlap;

static uint64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return 0;
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}
static uint64_t overlap(uint64_t offset, uint64_t bytes) {
    if (offset >= probe.bytes) return 0;
    uint64_t end = bytes > probe.bytes - offset ? probe.bytes : offset + bytes;
    uint64_t lo = offset > probe.ple_begin ? offset : probe.ple_begin;
    uint64_t hi = end < probe.ple_end ? end : probe.ple_end;
    return hi > lo ? hi - lo : 0;
}
static bool same_file(int fd) {
    struct stat s;
    return probe.bound && !fstat(fd, &s) && s.st_dev == probe.device &&
           s.st_ino == probe.inode && s.st_size == (off_t)probe.bytes;
}
static void proc_text(const char *path, const char *key) {
    char text[32768];
    FILE *f = fopen(path, "r");
    size_t n = f ? fread(text, 1, sizeof(text), f) : 0;
    if (!f || ferror(f) || n == sizeof(text)) probe.valid = false;
    if (f) fclose(f);
    fprintf(probe.log, ",\"%s\":\"", key);
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)text[i];
        if (c == '\n') fputs("\\n", probe.log);
        else if (c == '\r') fputs("\\r", probe.log);
        else if (c == '\t') fputs("\\t", probe.log);
        else if (c == '\\' || c == '"') { fputc('\\', probe.log); fputc(c, probe.log); }
        else if (c >= 32 && c < 127) fputc(c, probe.log);
        else fprintf(probe.log, "\\u%04x", c);
    }
    fputc('"', probe.log);
}
static void snapshot(const char *phase) {
    if (!probe.bound || !probe.log) return;
    uint64_t begin = now(), total = 0, ple = 0, lost = 0, gained = 0;
    bool okay = !mincore(probe.map, probe.bytes, probe.resident);
    probe.valid &= okay;
    memset(probe.bits, 0, probe.packed);
    if (okay) for (size_t i = 0; i < probe.pages; ++i) {
        bool present = (probe.resident[i] & 1) != 0;
        bool in_ple = i * UINT64_C(4096) >= probe.ple_begin && i * UINT64_C(4096) < probe.ple_end;
        total += present;
        ple += present && in_ple;
        lost += probe.snapshots && in_ple && (probe.previous[i] & 1) && !present;
        gained += probe.snapshots && in_ple && !(probe.previous[i] & 1) && present;
        if (present) probe.bits[i / 8] |= (unsigned char)(1u << (i % 8));
    }
    uint64_t end = now();
    if (fwrite(probe.bits, 1, probe.packed, probe.bitmap) != probe.packed ||
        fflush(probe.bitmap)) probe.valid = false;
    fprintf(probe.log, "{\"snapshot\":%u,\"phase\":\"%s\",\"begin_ns\":%" PRIu64
        ",\"end_ns\":%" PRIu64 ",\"resident_pages\":%" PRIu64
        ",\"ple_resident_pages\":%" PRIu64 ",\"ple_lost_since_previous\":%" PRIu64
        ",\"ple_gained_since_previous\":%" PRIu64 ",\"pread_calls\":%" PRIu64
        ",\"direct_pread_calls\":%" PRIu64 ",\"pread_returned_bytes\":%" PRIu64
        ",\"pread_ple_overlap\":%" PRIu64 ",\"copy_calls\":%" PRIu64
        ",\"copy_bytes\":%" PRIu64 ",\"copy_ple_overlap\":%" PRIu64
        ",\"advice_calls\":%" PRIu64 ",\"dontneed_calls\":%" PRIu64
        ",\"dontneed_ple_overlap\":%" PRIu64,
        probe.snapshots, phase, begin, end, total, ple, lost, gained,
        atomic_load(&reads), atomic_load(&direct_reads), atomic_load(&read_bytes),
        atomic_load(&read_ple_overlap), atomic_load(&copies), atomic_load(&copy_bytes),
        atomic_load(&copy_ple_overlap), atomic_load(&advice_calls), atomic_load(&dontneed_calls),
        atomic_load(&dontneed_ple_overlap));
    proc_text("/proc/meminfo", "meminfo");
    proc_text("/proc/vmstat", "vmstat");
    proc_text("/proc/pressure/memory", "memory_pressure");
    proc_text("/proc/self/io", "process_io");
    fprintf(probe.log, ",\"valid\":%s}\n", probe.valid ? "true" : "false");
    if (fflush(probe.log)) probe.valid = false;
    memcpy(probe.previous, probe.resident, probe.pages);
    ++probe.snapshots;
}
static void end_probe(void) {
    int saved = errno;
    if (probe.bound) snapshot("process-exit");
    probe.bound = false;
    if (probe.log) fclose(probe.log);
    if (probe.bitmap) fclose(probe.bitmap);
    if (probe.map) munmap(probe.map, probe.bytes);
    free(probe.resident); free(probe.previous); free(probe.bits);
    errno = saved;
}
static bool number(const char *key, uint64_t *out) {
    const char *s = getenv(key); char *end = NULL;
    if (!s || !*s || *s == '-') return false;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno || !end || *end) return false;
    *out = v; return true;
}
static void bind(const lie_weight_upload_region *r, size_t count) {
    const char *path = getenv("LIE_DIAG_UPLOAD_RESIDENCY");
    if (!path || !*path) return;
    struct stat s;
    uint64_t offset, length;
    bool okay = !probe.bound && count == 1 && r && !fstat(r[0].descriptor, &s) &&
        s.st_uid == geteuid() && s.st_size > 0 && (uint64_t)s.st_size == r[0].bytes &&
        r[0].bytes <= SIZE_MAX && sysconf(_SC_PAGESIZE) == 4096 &&
        number("LIE_DIAG_UPLOAD_PLE_OFFSET", &offset) &&
        number("LIE_DIAG_UPLOAD_PLE_BYTES", &length) && length &&
        offset % 4096 == 0 && length % 4096 == 0 && offset <= r[0].bytes &&
        length <= r[0].bytes - offset;
    if (!okay) { fprintf(stderr, "{\"upload_probe_binding\":false}\n"); return; }
    probe.bytes = (size_t)r[0].bytes;
    probe.pages = probe.bytes / 4096 + (probe.bytes % 4096 != 0);
    probe.packed = probe.pages / 8 + (probe.pages % 8 != 0);
    probe.ple_begin = offset; probe.ple_end = offset + length;
    probe.device = s.st_dev; probe.inode = s.st_ino;
    probe.map = mmap(NULL, probe.bytes, PROT_NONE, MAP_SHARED, r[0].descriptor, 0);
    if (probe.map == MAP_FAILED) probe.map = NULL;
    probe.resident = calloc(probe.pages, 1);
    probe.previous = calloc(probe.pages, 1);
    probe.bits = calloc(probe.packed, 1);
    char output[4096];
    okay = probe.map && probe.resident && probe.previous && probe.bits;
    if (snprintf(output, sizeof output, "%s.jsonl", path) >= (int)sizeof output) okay = false;
    int fd = okay ? open(output, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600) : -1;
    probe.log = fd >= 0 ? fdopen(fd, "w") : NULL;
    if (!probe.log && fd >= 0) close(fd);
    if (snprintf(output, sizeof output, "%s.bits", path) >= (int)sizeof output) okay = false;
    fd = okay ? open(output, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600) : -1;
    probe.bitmap = fd >= 0 ? fdopen(fd, "w") : NULL;
    if (!probe.bitmap && fd >= 0) close(fd);
    okay = okay && probe.log && probe.bitmap;
    if (!okay) { end_probe(); memset(&probe, 0, sizeof probe); fprintf(stderr, "{\"upload_probe_binding\":false}\n"); return; }
    probe.bound = probe.valid = true;
    if (atexit(end_probe)) probe.valid = false;
    fprintf(probe.log, "{\"schema\":\"lie.upload-residency.v1\",\"pid\":%ld,\"device\":%ju,"
        "\"inode\":%ju,\"bytes\":%zu,\"pages\":%zu,\"bitmap_bytes\":%zu,\"ple_offset\":%" PRIu64
        ",\"ple_bytes\":%" PRIu64 ",\"payload_touched\":false}\n",
        (long)getpid(), (uintmax_t)probe.device, (uintmax_t)probe.inode, probe.bytes,
        probe.pages, probe.packed, offset, length);
    snapshot("before-upload");
}
lie_status __real_lie_weight_upload_open(const lie_weight_upload_region *, size_t,
    const lie_weight_upload_operations *, lie_weight_upload **, lie_error *);
lie_status __wrap_lie_weight_upload_open(const lie_weight_upload_region *r, size_t n,
    const lie_weight_upload_operations *ops, lie_weight_upload **out, lie_error *e) {
    int saved = errno; bind(r, n); errno = saved;
    lie_status rc = __real_lie_weight_upload_open(r, n, ops, out, e);
    if (probe.bound && out && *out) { probe.owner = *out; atomic_store(&uploading, true); }
    return rc;
}
lie_status __real_lie_weight_upload_copy(lie_weight_upload *, uint32_t, uint64_t, size_t, void *, lie_error *);
lie_status __wrap_lie_weight_upload_copy(lie_weight_upload *p, uint32_t shard,
    uint64_t offset, size_t bytes, void *destination, lie_error *e) {
    int saved = errno;
    if (probe.bound && p == probe.owner) {
        atomic_fetch_add(&copies, 1); atomic_fetch_add(&copy_bytes, bytes);
        atomic_fetch_add(&copy_ple_overlap, overlap(offset, bytes));
        fprintf(probe.log, "{\"copy\":true,\"shard\":%u,\"offset\":%" PRIu64 ",\"bytes\":%zu}\n", shard, offset, bytes);
    }
    errno = saved;
    return __real_lie_weight_upload_copy(p, shard, offset, bytes, destination, e);
}
lie_status __real_lie_weight_upload_finish(lie_weight_upload *, lie_error *);
lie_status __wrap_lie_weight_upload_finish(lie_weight_upload *p, lie_error *e) {
    lie_status rc = __real_lie_weight_upload_finish(p, e); int saved = errno;
    if (probe.bound && p == probe.owner && rc == LIE_OK) snapshot("after-upload-finish");
    errno = saved; return rc;
}
lie_status __real_lie_weight_upload_close(lie_weight_upload **, lie_error *);
lie_status __wrap_lie_weight_upload_close(lie_weight_upload **p, lie_error *e) {
    bool own = probe.bound && p && *p && *p == probe.owner;
    lie_status rc = __real_lie_weight_upload_close(p, e); int saved = errno;
    if (own && !*p) { atomic_store(&uploading, false); snapshot("after-upload-close"); probe.owner = NULL; }
    errno = saved; return rc;
}
ssize_t lie_diag_residency_pread(int, void *, size_t, off_t);
ssize_t __wrap_pread(int fd, void *p, size_t n, off_t offset) {
    int saved = errno;
    bool own = atomic_load(&uploading) && offset >= 0 && same_file(fd);
    int flags = own ? fcntl(fd, F_GETFL) : -1;
    bool direct = flags >= 0 && (flags & O_DIRECT);
    errno = saved;
    ssize_t rc = lie_diag_residency_pread(fd, p, n, offset); saved = errno;
    if (own) {
        atomic_fetch_add(&reads, 1); atomic_fetch_add(&direct_reads, direct);
        if (rc > 0) {
            atomic_fetch_add(&read_bytes, (uint64_t)rc);
            atomic_fetch_add(&read_ple_overlap, overlap((uint64_t)offset, (uint64_t)rc));
        }
    }
    errno = saved; return rc;
}
int __real_posix_fadvise(int, off_t, off_t, int);
int __wrap_posix_fadvise(int fd, off_t offset, off_t length, int advice) {
    int saved = errno;
    bool own = same_file(fd);
    errno = saved;
    int rc = __real_posix_fadvise(fd, offset, length, advice); saved = errno;
    if (own) {
        atomic_fetch_add(&advice_calls, 1);
        if (advice == POSIX_FADV_DONTNEED) {
            atomic_fetch_add(&dontneed_calls, 1);
            if (offset >= 0 && length >= 0)
                atomic_fetch_add(&dontneed_ple_overlap, overlap((uint64_t)offset,
                    length ? (uint64_t)length : probe.bytes));
        }
        fprintf(probe.log, "{\"advice\":%d,\"offset\":%jd,\"bytes\":%jd,\"rc\":%d}\n",
            advice, (intmax_t)offset, (intmax_t)length, rc);
    }
    errno = saved; return rc;
}
