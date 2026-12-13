/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "lie/row_reader.h"
#include <assert.h>
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

enum { WIDTH = 160, ROWS = 1152, FIRST = 1027, COUNT = FIRST+1 };

static void check_rows(lie_row_reader *r, size_t count, unsigned tag) {
    uint32_t ids[COUNT];
    float *out = malloc(count*WIDTH*sizeof(*out));
    assert(out);
    for (size_t i = 0; i < count; ++i)
        ids[i] = (uint32_t)(FIRST-1-i%FIRST);
    lie_row_ticket ticket;
    assert(lie_row_reader_submit(r, ids, count, out, count*WIDTH,
                                 LIE_ROW_DEMAND, tag, &ticket) == LIE_ROW_OK);
    lie_row_completion c;
    assert(lie_row_reader_wait(r, ticket, &c) == LIE_ROW_OK);
    assert(c.status == LIE_ROW_OK && c.rows == count && c.tag == tag);
    for (size_t i = 0; i < count; ++i)
        for (size_t j = 0; j < WIDTH; ++j)
            assert(out[i*WIDTH+j] == 1.f + ((ids[i]+j) % 128)/128.f);
    free(out);
}

int main(void) {
    int fd = open(".", O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
    assert(fd >= 0);
    for (unsigned i = 0; i < ROWS; ++i) {
        uint16_t data[WIDTH];
        for (unsigned j = 0; j < WIDTH; ++j)
            data[j] = (uint16_t)(0x3f80 + ((i+j)%128));
        assert(pwrite(fd, data, sizeof data, 4096+i*sizeof data) == sizeof data);
    }
    lie_row_reader_options opts;
    lie_row_reader_options_init(&opts);
    opts.descriptor = fd;
    opts.elements = WIDTH;
    opts.rows = ROWS;
    opts.offset = 4096;
    opts.io = LIE_ROW_BUFFERED;
    opts.readers = 4;
    opts.cache_bytes = 0;
    lie_row_reader *reader = NULL;
    assert(lie_row_reader_create(&opts, &reader) == LIE_ROW_OK);
    assert(close(fd) == 0);
    check_rows(reader, COUNT, 1);
    check_rows(reader, 16, 2);
    check_rows(reader, COUNT, 3);
    assert(lie_row_reader_close(&reader, NULL) == LIE_ROW_OK && !reader);
    return 0;
}
