/* SPDX-License-Identifier: MIT */
/* Private synthetic bytes only. No model, GPU, cache eviction or host tuning. */
#define _GNU_SOURCE 1
#include "lie/row_reader.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

bool lie_row_service_begin(void);
void lie_row_service_end(lie_row_ticket, const lie_row_completion *);
ssize_t __wrap_pread(int, void *, size_t, off_t);
static const char *mode;
static _Thread_local unsigned samples;
int __real_mincore(void *, size_t, unsigned char *);
int __wrap_mincore(void *address, size_t n, unsigned char *vec) {
    if (!strcmp(mode, "mincore-error")) { errno = EAGAIN; return -1; }
    if (!strcmp(mode, "known-masks")) {
        for (size_t i = 0; i < n / 4096; ++i) vec[i] = samples % 2 ? 0xff : 0xfe;
        ++samples;
        return 0; /* Upper bits are deliberately nonzero and must be ignored. */
    }
    return __real_mincore(address, n, vec);
}
int main(int argc, char **argv) {
    assert(argc == 2);
    mode = argv[1];
    char path[] = "/tmp/lie-row-residency-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0 && !unlink(path));
    enum { ROWS = 8192, WIDTH = 160, REQUEST = 1024, OFFSET = 64 };
    size_t size = OFFSET + (size_t)ROWS * WIDTH * 2;
    unsigned char *encoded = malloc(size);
    float *out = malloc((size_t)REQUEST * WIDTH * sizeof(float));
    uint32_t ids[REQUEST];
    assert(encoded && out);
    memset(encoded, 0x71, OFFSET);
    for (size_t r = 0; r < ROWS; ++r)
        for (unsigned x = 0; x < WIDTH; ++x) {
            uint16_t bits = (uint16_t)(0x3000 + ((r * 13 + x * 7) % 0x1000));
            encoded[OFFSET + r * WIDTH * 2 + x * 2] = (unsigned char)bits;
            encoded[OFFSET + r * WIDTH * 2 + x * 2 + 1] = (unsigned char)(bits >> 8);
        }
    assert(write(fd, encoded, size) == (ssize_t)size);
    lie_row_reader_options options;
    lie_row_reader_options_init(&options);
    options.descriptor = fd;
    options.offset = OFFSET;
    options.rows = ROWS;
    options.elements = WIDTH;
    options.readers = 2;
    options.cache_bytes = 0;
    options.io = LIE_ROW_BUFFERED;
    lie_row_reader *reader = NULL;
    assert(lie_row_reader_create(&options, &reader) == LIE_ROW_OK);
    if (!strcmp(mode, "forward-errors")) {
        unsigned char bytes[320];
        errno = ENOTTY;
        assert(__wrap_pread(fd, bytes, sizeof(bytes), OFFSET) == 320 && errno == ENOTTY);
        assert(lie_row_service_begin());
        errno = ENOTTY;
        assert(__wrap_pread(fd, bytes, sizeof(bytes), OFFSET) == 320 && errno == ENOTTY);
        errno = 0;
        assert(__wrap_pread(-1, bytes, sizeof(bytes), OFFSET) == -1 && errno == EBADF);
        assert(!ftruncate(fd, OFFSET));
        assert(__wrap_pread(fd, bytes, sizeof(bytes), OFFSET) == 0);
        struct timespec ts;
        assert(!clock_gettime(CLOCK_MONOTONIC, &ts));
        lie_row_completion c = {.rows=1024, .elements=163840, .submitted_ns=1,
            .ready_ns=(uint64_t)ts.tv_sec*1000000000+(uint64_t)ts.tv_nsec};
        lie_row_service_end((lie_row_ticket){1, 1, 0}, &c);
        int error = 0;
        assert(lie_row_reader_close(&reader, &error) == LIE_ROW_OK && !reader && !error);
        assert(!close(fd));
        free(encoded);
        free(out);
        return 0;
    }
    for (unsigned i = 0; i < REQUEST; ++i) ids[i] = (i * 17u) % ROWS;
    bool disabled = !strcmp(mode, "disabled");
    assert(lie_row_service_begin() == !disabled);
    if (!strcmp(mode, "overlap")) assert(!lie_row_service_begin());
    lie_row_ticket ticket;
    assert(lie_row_reader_submit(reader, ids, REQUEST, out, REQUEST * WIDTH,
                                LIE_ROW_DEMAND, 71, &ticket) == LIE_ROW_OK);
    lie_row_completion done;
    assert(lie_row_reader_wait(reader, ticket, &done) == LIE_ROW_OK && done.status == LIE_ROW_OK);
    lie_row_service_end(ticket, &done);
    for (size_t i = 0; i < REQUEST; ++i)
        for (unsigned x = 0; x < WIDTH; ++x) {
            uint32_t got;
            memcpy(&got, out + i * WIDTH + x, 4);
            assert(got == (uint32_t)(0x3000 + ((ids[i] * 13 + x * 7) % 0x1000)) << 16);
        }
    int error = 0;
    assert(lie_row_reader_close(&reader, &error) == LIE_ROW_OK && !reader && !error);
    assert(!close(fd));
    free(encoded);
    free(out);
    return 0;
}
