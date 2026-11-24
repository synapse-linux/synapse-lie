/* SPDX-License-Identifier: MIT */
/* Private BF16 file; actual wrapper, caller descriptor and value invariants. */
#define _GNU_SOURCE 1
#include "lie/row_reader.h"
#include <assert.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(void) {
    char name[] = "/tmp/lie-row-advice-XXXXXX";
    int fd = mkstemp(name);
    assert(fd >= 0 && !unlink(name));
    uint16_t values[1024 * 160];
    for (unsigned i = 0; i < 1024 * 160; ++i) values[i] = (uint16_t)(0x3000 + i % 0x1000);
    assert(write(fd, values, sizeof(values)) == (ssize_t)sizeof(values));
    int flags = fcntl(fd, F_GETFL);
    off_t pos = lseek(fd, 0, SEEK_CUR);
    lie_row_reader_options o;
    lie_row_reader_options_init(&o);
    o.descriptor = fd; o.rows = 1024; o.elements = 160;
    o.readers = 2; o.cache_bytes = 0; o.io = LIE_ROW_BUFFERED;
    lie_row_reader *r = NULL;
    assert(lie_row_reader_create(&o, &r) == LIE_ROW_OK);
    assert(fcntl(fd, F_GETFL) == flags && lseek(fd, 0, SEEK_CUR) == pos);
    uint32_t ids[] = {1023, 1, 1023, 77};
    float output[4 * 160];
    lie_row_ticket t;
    assert(lie_row_reader_submit(r, ids, 4, output, 4 * 160, LIE_ROW_DEMAND, 1, &t) == LIE_ROW_OK);
    lie_row_completion c;
    assert(lie_row_reader_wait(r, t, &c) == LIE_ROW_OK && c.status == LIE_ROW_OK);
    for (unsigned row = 0; row < 4; ++row)
        for (unsigned dim = 0; dim < 160; ++dim) {
            uint32_t bits;
            memcpy(&bits, output + row * 160 + dim, sizeof(bits));
            assert(bits == (uint32_t)values[ids[row] * 160 + dim] << 16);
        }
    assert(lie_row_reader_close(&r, NULL) == LIE_ROW_OK && !r);
    assert(!close(fd));
}
