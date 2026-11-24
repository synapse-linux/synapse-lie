/* SPDX-License-Identifier: MIT */
/* Private cold-boundary binding. Never changes bytes, reader policy or arithmetic.
 * The caller must first qualify the complete backing bytes and freeze both stat
 * identities. The inherited read-only descriptor stays caller-owned. */
#define _GNU_SOURCE
#include "lie/row_reader.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { ID_WORDS = 7, WORDS = 2 * ID_WORDS + 3 };
/* dev,ino,size,mtime_sec,mtime_nsec,ctime_sec,ctime_nsec for source and backing;
 * then source offset, row count, elements. No path or environment is read in PP. */
static bool number(const char **cursor, uint64_t *out, char delimiter) {
    const char *s = *cursor;
    if (*s < '0' || *s > '9' || (*s == '0' && s[1] >= '0' && s[1] <= '9'))
        return false;
    uint64_t value = 0;
    do {
        unsigned digit = (unsigned)(*s - '0');
        if (value > (UINT64_MAX - digit) / 10) return false;
        value = value * 10 + digit;
        ++s;
    } while (*s >= '0' && *s <= '9');
    if (*s != delimiter) return false;
    *cursor = s + (delimiter != 0);
    *out = value;
    return true;
}

static bool stat_matches(const struct stat *st, const uint64_t *id) {
    return S_ISREG(st->st_mode) && st->st_size >= 0 &&
        st->st_mtim.tv_sec >= 0 && st->st_ctim.tv_sec >= 0 &&
        (uint64_t)st->st_dev == id[0] && (uint64_t)st->st_ino == id[1] &&
        (uint64_t)st->st_size == id[2] && (uint64_t)st->st_mtim.tv_sec == id[3] &&
        (uint64_t)st->st_mtim.tv_nsec == id[4] &&
        (uint64_t)st->st_ctim.tv_sec == id[5] && (uint64_t)st->st_ctim.tv_nsec == id[6];
}

lie_row_status __real_lie_row_reader_create(const lie_row_reader_options *, lie_row_reader **);

lie_row_status __wrap_lie_row_reader_create(const lie_row_reader_options *o,
                                           lie_row_reader **out) {
    const char *enabled = getenv("LIE_DIAG_ROW_BACKING");
    if (!enabled || !strcmp(enabled, "0"))
        return __real_lie_row_reader_create(o, out);
    int entry_errno = errno;
    const char *fd_text = getenv("LIE_DIAG_ROW_BACKING_FD");
    const char *id_text = getenv("LIE_DIAG_ROW_BACKING_ID");
    uint64_t words[WORDS], descriptor = 0;
    struct stat source, backing;
    if (strcmp(enabled, "1") || !o || !out ||
        o->abi_version != LIE_ROW_READER_ABI || o->struct_bytes != sizeof(*o) ||
        o->encoding != LIE_WEIGHT_ENCODING_BF16 || o->elements != 160 ||
        !o->rows || o->rows > UINT64_MAX / 320 ||
        !fd_text || !id_text || !number(&fd_text, &descriptor, 0) ||
        descriptor > INT_MAX || (int)descriptor == o->descriptor)
        goto invalid;
    for (unsigned i = 0; i < WORDS; ++i)
        if (!number(&id_text, &words[i], i + 1 == WORDS ? 0 : ',')) goto invalid;
    int fd = (int)descriptor;
    int flags = fcntl(fd, F_GETFL);
    if (flags < 0 || (flags & O_ACCMODE) != O_RDONLY ||
        fstat(o->descriptor, &source) || fstat(fd, &backing) ||
        !stat_matches(&source, words) || !stat_matches(&backing, words + ID_WORDS) ||
        (source.st_dev == backing.st_dev && source.st_ino == backing.st_ino) ||
        (backing.st_mode & 0222) || o->offset != words[14] ||
        o->rows != words[15] || o->elements != words[16] ||
        words[9] != o->rows * 320 ||
        o->offset > words[2] || o->rows * 320 > words[2] - o->offset)
        goto invalid;
    lie_row_reader_options bound = *o;
    bound.descriptor = fd;
    bound.offset = 0;
    errno = entry_errno;
    lie_row_status status = __real_lie_row_reader_create(&bound, out);
    int saved_errno = errno;
    fprintf(stderr, "LIE_ROW_BACKING_CREATE {\"status\":%u,\"source_device\":%" PRIu64
        ",\"source_inode\":%" PRIu64 ",\"source_offset\":%" PRIu64
        ",\"backing_device\":%" PRIu64 ",\"backing_inode\":%" PRIu64
        ",\"backing_bytes\":%" PRIu64 ",\"rows\":%" PRIu64
        ",\"elements\":%u,\"io_policy\":%u,\"cache_bytes\":%zu,\"readers\":%u}\n",
        (unsigned)status, words[0], words[1], o->offset, words[7], words[8], words[9],
        o->rows, o->elements, (unsigned)o->io, o->cache_bytes, o->readers);
    errno = saved_errno;
    return status;
invalid:
    fprintf(stderr, "LIE_ROW_BACKING_REJECT {\"status\":%u}\n", (unsigned)LIE_ROW_INVALID);
    errno = entry_errno;
    return LIE_ROW_INVALID;
}
