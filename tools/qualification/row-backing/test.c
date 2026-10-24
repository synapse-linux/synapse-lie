/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "lie/row_reader.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { ROWS = 32, WIDTH = 160, OFFSET = 4096, BYTES = ROWS * WIDTH * 2 };
static void identity(int fd, uint64_t *v) {
    struct stat st;
    assert(!fstat(fd, &st));
    uint64_t a[] = {(uint64_t)st.st_dev, (uint64_t)st.st_ino, (uint64_t)st.st_size,
        (uint64_t)st.st_mtim.tv_sec, (uint64_t)st.st_mtim.tv_nsec,
        (uint64_t)st.st_ctim.tv_sec, (uint64_t)st.st_ctim.tv_nsec};
    memcpy(v, a, sizeof(a));
}
static void binding(const uint64_t *v, const char *suffix) {
    char text[1024];
    size_t used = 0;
    for (unsigned i = 0; i < 17; ++i) {
        int n = snprintf(text + used, sizeof(text) - used, "%s%" PRIu64,
                         i ? "," : "", v[i]);
        assert(n > 0 && (size_t)n < sizeof(text) - used);
        used += (size_t)n;
    }
    assert(strlen(suffix) < sizeof(text) - used);
    strcpy(text + used, suffix);
    assert(!setenv("LIE_DIAG_ROW_BACKING_ID", text, 1));
}
int main(int argc, char **argv) {
    assert(argc == 2);
    const char *mode = argv[1];
    char src_path[] = "/tmp/lie-row-backing-source-XXXXXX";
    char dst_path[] = "/tmp/lie-row-backing-target-XXXXXX";
    int src = mkstemp(src_path), target_rw = mkstemp(dst_path);
    assert(src >= 0 && target_rw >= 0);
    uint16_t data[ROWS * WIDTH];
    for (unsigned i = 0; i < ROWS * WIDTH; ++i) data[i] = (uint16_t)(0x3f00u + i % 192);
    assert(pwrite(src, data, BYTES, OFFSET) == BYTES);
    assert(pwrite(target_rw, data, BYTES, 0) == BYTES);
    assert(!fchmod(target_rw, 0400));
    int target = open(dst_path, O_RDONLY | O_CLOEXEC);
    assert(target >= 0 && !unlink(src_path) && !unlink(dst_path));
    lie_row_reader_options o;
    lie_row_reader_options_init(&o);
    o.descriptor = src; o.offset = OFFSET; o.rows = ROWS; o.elements = WIDTH;
    o.readers = 2; o.io = LIE_ROW_BUFFERED; o.cache_bytes = 0;
    uint64_t v[17];
    identity(src, v); identity(target, v + 7);
    v[14] = OFFSET; v[15] = ROWS; v[16] = WIDTH;
    bool positive = !strcmp(mode, "exact") || !strcmp(mode, "off");
    assert(!setenv("LIE_DIAG_ROW_BACKING", !strcmp(mode, "off") ? "0" : "1", 1));
    char fd[32]; snprintf(fd, sizeof(fd), "%d", target);
    if (!strcmp(mode, "invalid-flag")) assert(!setenv("LIE_DIAG_ROW_BACKING", "yes", 1));
    else if (!strcmp(mode, "fd-leading-zero")) snprintf(fd, sizeof(fd), "0%d", target);
    else if (!strcmp(mode, "fd-overflow")) strcpy(fd, "18446744073709551616");
    else if (!strcmp(mode, "wrong-source")) ++v[1];
    else if (!strcmp(mode, "wrong-backing")) ++v[8];
    else if (!strcmp(mode, "stale-time")) ++v[13];
    else if (!strcmp(mode, "writable-mode")) {
        assert(!fchmod(target_rw, 0600)); identity(target, v + 7);
    } else if (!strcmp(mode, "writable-fd")) snprintf(fd, sizeof(fd), "%d", target_rw);
    else if (!strcmp(mode, "alias")) {
        snprintf(fd, sizeof(fd), "%d", src); identity(src, v + 7);
    } else if (!strcmp(mode, "truncated")) {
        assert(!ftruncate(target_rw, BYTES - 2)); identity(target, v + 7);
    } else if (!strcmp(mode, "format")) o.encoding = LIE_WEIGHT_ENCODING_IQ4_NL;
    else if (!strcmp(mode, "geometry")) o.elements = 128;
    else if (!strcmp(mode, "invalid-ABI")) --o.struct_bytes;
    else if (!strcmp(mode, "offset")) --v[14];
    else if (!strcmp(mode, "range")) {o.rows = ROWS + 1; v[15] = o.rows;}
    else if (!strcmp(mode, "closed-fd")) {assert(!close(target)); target = -1;}
    else assert(positive || !strcmp(mode, "extra-metadata"));
    assert(!setenv("LIE_DIAG_ROW_BACKING_FD", fd, 1));
    binding(v, !strcmp(mode, "extra-metadata") ? ",0" : "");
    lie_row_reader *reader = NULL;
    errno = EDOM;
    lie_row_status result = lie_row_reader_create(&o, &reader);
    if (!positive) {
        assert(result == LIE_ROW_INVALID && !reader && errno == EDOM);
    } else {
        assert(result == LIE_ROW_OK && reader);
        /* The qualified backing FD is borrowed only at create; the reader's
         * reopened descriptor owns the bytes throughout asynchronous I/O. */
        assert(!close(src)); src = -1;
        assert(!close(target)); target = -1;
        uint32_t ids[] = {0, ROWS - 1, 9, 9, 17};
        float output[5 * WIDTH];
        lie_row_ticket ticket;
        assert(lie_row_reader_submit(reader, ids, 5, output, 5 * WIDTH,
                    LIE_ROW_DEMAND, 3, &ticket) == LIE_ROW_OK);
        lie_row_completion completion;
        assert(lie_row_reader_wait(reader, ticket, &completion) == LIE_ROW_OK);
        /* wait is the blocking collect: the ticket is already retired. */
        assert(lie_row_reader_collect(reader, ticket, &completion) == LIE_ROW_STALE);
        for (unsigned row = 0; row < 5; ++row)
            for (unsigned dim = 0; dim < WIDTH; ++dim) {
                uint32_t bits;
                memcpy(&bits, output + row * WIDTH + dim, sizeof(bits));
                assert(bits == (uint32_t)data[ids[row] * WIDTH + dim] << 16);
            }
        int detail = 0;
        assert(lie_row_reader_close(&reader, &detail) == LIE_ROW_OK && !reader);
    }
    if (src >= 0) assert(!close(src));
    if (target >= 0) assert(!close(target));
    assert(!close(target_rw));
    return 0;
}
