/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "lie/row_reader.h"
#include <assert.h>
#include <dirent.h>
#include <fcntl.h>
#include <stdint.h>
#include <sys/stat.h>
#include <unistd.h>

static int descriptors(void) {
    DIR *dir = opendir("/proc/self/fd");
    assert(dir);
    int count = 0;
    while (readdir(dir)) ++count;
    assert(closedir(dir) == 0);
    return count;
}

int main(void) {
    enum { WIDTH = 160, ROWS = 128, OFFSET = 4096 };
    int fd = open(".", O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
    assert(fd >= 0);
    uint16_t data[ROWS][WIDTH];
    for (unsigned i = 0; i < ROWS; ++i)
        for (unsigned j = 0; j < WIDTH; ++j)
            data[i][j] = (uint16_t)(0x3f80 + ((i+j) % 128));
    assert(pwrite(fd, data, sizeof data, OFFSET) == sizeof data);
    struct stat initial, final;
    assert(fstat(fd, &initial) == 0);
    lie_row_reader_options opts;
    lie_row_reader_options_init(&opts);
    opts.descriptor = fd;
    opts.elements = WIDTH;
    opts.rows = ROWS;
    opts.io = LIE_ROW_BUFFERED;
    opts.readers = 2;
    opts.cache_bytes = 0;
    lie_row_reader *reader = NULL;
    int before = descriptors();
    assert(lie_row_reader_create(&opts, &reader) == LIE_ROW_INVALID && !reader);
    opts.offset = OFFSET;
    --opts.rows;
    assert(lie_row_reader_create(&opts, &reader) == LIE_ROW_INVALID && !reader);
    ++opts.rows;
    assert(descriptors() == before);
    assert(lie_row_reader_create(&opts, &reader) == LIE_ROW_OK);
    /* Change one synthetic row after cloning to detect reads from the source. */
    uint16_t zero = 0;
    assert(pwrite(fd, &zero, sizeof zero, OFFSET) == sizeof zero);
    uint32_t ids[] = {127, 0, 12, 13, 64, 0};
    float out[6 * WIDTH];
    lie_row_ticket ticket;
    assert(lie_row_reader_submit(reader, ids, 6, out, 6 * WIDTH, LIE_ROW_DEMAND,
                                 1, &ticket) == LIE_ROW_OK);
    lie_row_completion c;
    assert(lie_row_reader_wait(reader, ticket, &c) == LIE_ROW_OK);
    assert(c.status == LIE_ROW_OK && c.rows == 6);
    for (unsigned i = 0; i < 6; ++i)
        for (unsigned j = 0; j < WIDTH; ++j)
            assert(out[i*WIDTH+j] == 1.f + ((ids[i]+j) % 128)/128.f);
    assert(lie_row_reader_close(&reader, NULL) == LIE_ROW_OK && !reader);
    assert(descriptors() == before);
    assert(fstat(fd, &final) == 0 && initial.st_ino == final.st_ino && initial.st_size == final.st_size);
    assert(close(fd) == 0);
    return 0;
}
