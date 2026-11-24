/* SPDX-License-Identifier: MIT */
/* Link-only creation witness. No calls or counters in the read hot path. */
#define _GNU_SOURCE 1
#include "lie/row_reader.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <sys/stat.h>

static _Thread_local struct {
    bool active, valid;
    int source_fd, result;
    unsigned calls;
    dev_t device;
    ino_t inode;
} probe;

int __real_posix_fadvise(int, off_t, off_t, int);
int __wrap_posix_fadvise(int fd, off_t offset, off_t bytes, int advice) {
    int result = __real_posix_fadvise(fd, offset, bytes, advice);
    int saved = errno;
    if (probe.active) {
        struct stat s;
        probe.valid = probe.valid && fd != probe.source_fd &&
            !fstat(fd, &s) && s.st_dev == probe.device && s.st_ino == probe.inode &&
            offset == 0 && bytes == 0 && advice == POSIX_FADV_RANDOM;
        ++probe.calls;
        probe.result = result;
    }
    errno = saved;
    return result;
}

lie_row_status __real_lie_row_reader_create(const lie_row_reader_options *, lie_row_reader **);
lie_row_status __wrap_lie_row_reader_create(const lie_row_reader_options *o, lie_row_reader **out) {
    if (!o || o->encoding != LIE_WEIGHT_ENCODING_BF16 || o->elements != 160)
        return __real_lie_row_reader_create(o, out);
    int entry_errno = errno;
    struct stat s;
    bool valid = !probe.active && !fstat(o->descriptor, &s);
    probe.active = true;
    probe.valid = valid;
    probe.source_fd = o->descriptor;
    probe.device = valid ? s.st_dev : 0;
    probe.inode = valid ? s.st_ino : 0;
    probe.calls = 0;
    probe.result = 0;
    errno = entry_errno;
    lie_row_status result = __real_lie_row_reader_create(o, out);
    int saved = errno;
    probe.active = false;
    lie_row_reader_info info = {0};
    int info_status = result == LIE_ROW_OK ? (int)lie_row_reader_describe(*out, &info) : -1;
    fprintf(stderr, "{\"row_advice_probe\":true,\"valid\":%s,\"status\":%d,"
        "\"info_status\":%d,\"direct\":%s,\"readers\":%u,\"random_calls\":%u,"
        "\"advice_result\":%d,\"device\":%" PRIu64 ",\"inode\":%" PRIu64 "}\n",
        probe.valid ? "true" : "false", (int)result, info_status,
        info.direct ? "true" : "false", info.readers, probe.calls, probe.result,
        (uint64_t)probe.device, (uint64_t)probe.inode);
    errno = saved;
    return result;
}
