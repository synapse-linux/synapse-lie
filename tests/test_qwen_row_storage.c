/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "lie/qwen_row_backing.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static lie_row_reader_options original;
static lie_backing_status backing_status;
static int backing_fd = -1, temporary_fd = -1, open_calls, reader_calls, close_calls;
static bool reused, fail_reader, partial_reader, fail_close;

lie_backing_status __wrap_lie_qwen_row_backing_open(const lie_row_reader_options *o,
    const char *architecture, lie_backing_result *out) {
    ++open_calls;
    assert(!memcmp(o, &original, sizeof(*o)) && !strcmp(architecture, "gfx1151"));
    assert(out->descriptor == -1);
    if (backing_status == LIE_BACKING_OK) {
        temporary_fd = dup(backing_fd);
        assert(temporary_fd >= 0);
        *out = (lie_backing_result){.descriptor = temporary_fd, .reused = reused,
            .bytes = 64, .copy_ns = reused ? 0 : 123, .verify_ns = reused ? 0 : 456,
            .scratch_bytes = reused ? 0 : 2097152};
    }
    return backing_status;
}
lie_row_status __real_lie_row_reader_create(const lie_row_reader_options *, lie_row_reader **);
lie_row_status __wrap_lie_row_reader_create(const lie_row_reader_options *o, lie_row_reader **out) {
    ++reader_calls;
    lie_row_reader_options expected = original;
    if (backing_status == LIE_BACKING_OK) {
        expected.descriptor = temporary_fd;
        expected.offset = 0;
    }
    assert(!memcmp(o, &expected, sizeof(*o)));
    if (fail_reader) return LIE_ROW_LIMIT;
    lie_row_status rc = __real_lie_row_reader_create(o, out);
    assert(rc == LIE_ROW_OK && *out);
    return partial_reader ? LIE_ROW_IO : rc;
}
lie_backing_status __real_lie_backing_close(lie_backing_result *);
lie_backing_status __wrap_lie_backing_close(lie_backing_result *out) {
    ++close_calls;
    assert(__real_lie_backing_close(out) == LIE_BACKING_OK && out->descriptor == -1);
    return fail_close ? LIE_BACKING_IO : LIE_BACKING_OK;
}
static int fixture(bool prefix) {
    char path[] = "/tmp/lie-row-storage-XXXXXX";
    int writable = mkstemp(path);
    assert(writable >= 0);
    if (prefix) {
        unsigned char padding[64];
        memset(padding, 0xFF, sizeof(padding));
        assert(write(writable, padding, sizeof(padding)) == sizeof(padding));
    }
    uint16_t values[32];
    for (unsigned i = 0; i < 32; ++i) values[i] = (uint16_t)(0x3F80 + i);
    assert(write(writable, values, sizeof(values)) == sizeof(values));
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    assert(fd >= 0 && !unlink(path) && !close(writable));
    return fd;
}
int main(int argc, char **argv) {
    assert(argc == 2);
    const char *name = argv[1];
    backing_status = LIE_BACKING_OK;
    lie_row_status expected = LIE_ROW_OK;
    if (!strcmp(name, "reuse")) reused = true;
    else if (!strcmp(name, "unavailable")) backing_status = LIE_BACKING_UNAVAILABLE;
    else if (!strcmp(name, "busy")) backing_status = LIE_BACKING_BUSY;
    else if (!strcmp(name, "limit")) backing_status = LIE_BACKING_LIMIT;
    else if (!strcmp(name, "deadline")) backing_status = LIE_BACKING_DEADLINE;
    else if (!strcmp(name, "stale")) { backing_status = LIE_BACKING_STALE; expected = LIE_ROW_STALE; }
    else if (!strcmp(name, "invalid")) { backing_status = LIE_BACKING_INVALID; expected = LIE_ROW_INVALID; }
    else if (!strcmp(name, "io")) { backing_status = LIE_BACKING_IO; expected = LIE_ROW_IO; }
    else if (!strcmp(name, "reader-failure")) { fail_reader = true; expected = LIE_ROW_LIMIT; }
    else if (!strcmp(name, "partial-reader")) { partial_reader = true; expected = LIE_ROW_IO; }
    else if (!strcmp(name, "close-failure")) { fail_close = true; expected = LIE_ROW_IO; }
    else assert(!strcmp(name, "selected") || !strcmp(name, "bad-abi") ||
        !strcmp(name, "occupied") || !strcmp(name, "null"));
    int source_fd = fixture(true);
    backing_fd = fixture(false);
    lie_row_reader_options_init(&original);
    original.descriptor = source_fd; original.offset = 64;
    original.rows = 8; original.elements = 4; original.readers = 2;
    original.io = LIE_ROW_BUFFERED; original.encoding = LIE_WEIGHT_ENCODING_BF16;
    original.cache_bytes = 0;
    lie_row_reader *reader = NULL;
    lie_qwen_row_storage_info info = {.bytes = 12345}, saved_info = info;
    bool early = false;
    if (!strcmp(name, "bad-abi")) {
        original.abi_version = 0;
        assert(lie_qwen_row_storage_create(&original, "gfx1151", &reader, &info) == LIE_ROW_INVALID);
        early = true;
    } else if (!strcmp(name, "occupied")) {
        assert(__real_lie_row_reader_create(&original, &reader) == LIE_ROW_OK);
        lie_row_reader *saved = reader;
        assert(lie_qwen_row_storage_create(&original, "gfx1151", &reader, &info) == LIE_ROW_INVALID);
        assert(reader == saved);
        early = true;
    } else if (!strcmp(name, "null")) {
        assert(lie_qwen_row_storage_create(NULL, "gfx1151", &reader, &info) == LIE_ROW_INVALID);
        assert(lie_qwen_row_storage_create(&original, "gfx1151", NULL, &info) == LIE_ROW_INVALID);
        assert(lie_qwen_row_storage_create(&original, "gfx1151", &reader, NULL) == LIE_ROW_INVALID);
        early = true;
    } else {
        assert(lie_qwen_row_storage_create(&original, "gfx1151", &reader, &info) == expected);
        assert(open_calls == 1 && info.backing_status == backing_status);
        bool hard = backing_status == LIE_BACKING_STALE || backing_status == LIE_BACKING_INVALID ||
            backing_status == LIE_BACKING_IO;
        assert(reader_calls == !hard && close_calls == !hard);
        assert(info.selected == (backing_status == LIE_BACKING_OK));
        assert(info.close_status == (fail_close ? LIE_BACKING_IO : LIE_BACKING_OK));
        if (info.selected) {
            assert(info.bytes == 64 && info.reused == reused);
            assert(info.copy_ns == (reused ? 0 : 123) && info.verify_ns == (reused ? 0 : 456));
            errno = 0;
            assert(fcntl(temporary_fd, F_GETFD) == -1 && errno == EBADF);
        }
        assert((reader != NULL) == (!hard && !fail_reader));
    }
    if (early) {
        assert(!open_calls && !reader_calls && !close_calls);
        assert(!memcmp(&info, &saved_info, sizeof(info)));
    }
    if (reader) {
        /* The real reader owns a reopened FD after the temporary FD is closed.
         * Arbitrary order and duplicates must still produce exact BF16 rows. */
        const uint32_t ids[] = {7, 0, 3, 7};
        float values[16];
        lie_row_ticket ticket;
        lie_row_completion completion;
        assert(lie_row_reader_submit(reader, ids, 4, values, 16, LIE_ROW_DEMAND, 7, &ticket) == LIE_ROW_OK);
        assert(lie_row_reader_wait(reader, ticket, &completion) == LIE_ROW_OK && completion.status == LIE_ROW_OK);
        for (unsigned i = 0; i < 16; ++i) {
            uint32_t got;
            memcpy(&got, &values[i], sizeof(got));
            assert(got == (uint32_t)(0x3F80 + ids[i / 4] * 4 + i % 4) << 16);
        }
        assert(lie_row_reader_close(&reader, NULL) == LIE_ROW_OK && !reader);
    }
    assert(fcntl(source_fd, F_GETFD) >= 0 && fcntl(backing_fd, F_GETFD) >= 0);
    assert(!close(source_fd) && !close(backing_fd));
    printf("PASS %s\n", name);
    return 0;
}
