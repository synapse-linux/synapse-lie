/* SPDX-License-Identifier: MIT */
/* CPU-only table I/O contract, not inference or performance evidence. */
#define _POSIX_C_SOURCE 200809L
#include "lie/qwen_ngram.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { ELEMENTS = 160, ROWS = 67 };
static uint16_t encoded(unsigned row, unsigned dim) {
    const uint16_t edges[] = {0, 0x8000, 0x7f80, 0xff80, 0x7fc1, 1};
    return dim < sizeof(edges) / sizeof(*edges) ? edges[dim] :
        (uint16_t)(0x3c00u + ((row * 271u + dim * 37u) & 0x7ffu));
}

static void gather(int fd, lie_row_io mode) {
    lie_row_reader_options o;
    lie_row_reader_options_init(&o);
    o.descriptor = fd; o.rows = ROWS; o.elements = ELEMENTS;
    o.encoding = LIE_WEIGHT_ENCODING_BF16; o.readers = 2;
    o.cache_bytes = 0; o.io = mode;
    lie_row_reader *reader = NULL;
    assert(lie_row_reader_create(&o, &reader) == LIE_ROW_OK);
    const uint32_t ids[] = {66, 0, 13, 12, 66, 1, 65};
    enum { COUNT = sizeof(ids) / sizeof(*ids) };
    float out[COUNT * ELEMENTS];
    for (unsigned pass = 0; pass < 2; ++pass) {
        memset(out, 0xa5, sizeof(out));
        lie_row_ticket ticket;
        assert(lie_row_reader_submit(reader, ids, COUNT, out, COUNT * ELEMENTS,
                                    LIE_ROW_DEMAND, pass, &ticket) == LIE_ROW_OK);
        lie_row_completion result;
        assert(lie_row_reader_wait(reader, ticket, &result) == LIE_ROW_OK);
        assert(result.status == LIE_ROW_OK && result.tag == pass);
        for (unsigned row = 0; row < COUNT; ++row)
            for (unsigned dim = 0; dim < ELEMENTS; ++dim) {
                uint32_t bits;
                memcpy(&bits, out + row * ELEMENTS + dim, sizeof(bits));
                assert(bits == (uint32_t)encoded(ids[row], dim) << 16);
            }
    }
    lie_row_reader_info info;
    assert(lie_row_reader_describe(reader, &info) == LIE_ROW_OK);
    assert(info.row_bytes == 320 && info.readers == 2 && info.io_failures == 0);
    assert(info.active == 0 && info.output_bytes == 0);
    assert(info.submitted == 2 && info.collected == 2);
    if (mode == LIE_ROW_BUFFERED) assert(!info.direct);
    assert(lie_row_reader_close(&reader, NULL) == LIE_ROW_OK && !reader);
}

int main(void) {
    const char *targets[] = {NULL, "", "gfx1150", "gfx11510", "gfx1151x", "sm_121a"};
    for (unsigned i = 0; i < sizeof(targets) / sizeof(*targets); ++i)
        assert(lie_qwen_ngram_reader_io(LIE_WEIGHT_ENCODING_BF16, ELEMENTS,
                    LIE_ROW_DIRECT_AUTO, targets[i]) == LIE_ROW_DIRECT_AUTO);
    assert(lie_qwen_ngram_reader_io(LIE_WEIGHT_ENCODING_BF16, ELEMENTS,
                LIE_ROW_DIRECT_AUTO, "gfx1151:sramecc-") == LIE_ROW_BUFFERED);
    assert(lie_qwen_ngram_reader_io(LIE_WEIGHT_ENCODING_BF16, 128,
                LIE_ROW_DIRECT_AUTO, "gfx1151") == LIE_ROW_DIRECT_AUTO);
    assert(lie_qwen_ngram_reader_io(LIE_WEIGHT_ENCODING_IQ4_NL, ELEMENTS,
                LIE_ROW_DIRECT_AUTO, "gfx1151") == LIE_ROW_DIRECT_AUTO);
    assert(lie_qwen_ngram_reader_io(LIE_WEIGHT_ENCODING_BF16, ELEMENTS,
                LIE_ROW_DIRECT_REQUIRED, "gfx1151") == LIE_ROW_DIRECT_REQUIRED);
    assert(lie_qwen_ngram_reader_io(LIE_WEIGHT_ENCODING_BF16, ELEMENTS,
                LIE_ROW_BUFFERED, "gfx1151") == LIE_ROW_BUFFERED);
    char name[] = "/tmp/lie-ngram-io-XXXXXX";
    int fd = mkstemp(name);
    assert(fd >= 0 && unlink(name) == 0);
    for (unsigned row = 0; row < ROWS; ++row) {
        uint16_t data[ELEMENTS];
        for (unsigned dim = 0; dim < ELEMENTS; ++dim) data[dim] = encoded(row, dim);
        assert(write(fd, data, sizeof(data)) == sizeof(data));
    }
    gather(fd, LIE_ROW_DIRECT_AUTO);
    gather(fd, lie_qwen_ngram_reader_io(LIE_WEIGHT_ENCODING_BF16, ELEMENTS,
                                      LIE_ROW_DIRECT_AUTO, "gfx1151"));
    assert(close(fd) == 0);
    return 0;
}
