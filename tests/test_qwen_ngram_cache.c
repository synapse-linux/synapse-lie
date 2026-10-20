/* SPDX-License-Identifier: MIT */
/* CPU-only encoded-row fixture: no model forward or performance claim. */
#define _POSIX_C_SOURCE 200809L
#include "lie/qwen_ngram.h"
#include "lie/row_reader.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { DIM = 160, ROWS = 32769 };
static const uint32_t ids[] = {0, 16384, 32768, 0, 32768};

static uint16_t encoded(unsigned row, unsigned dim) {
    /* Asymmetric signs/exponents, including signed zero, infinity and NaN.
     * The independent oracle extends BF16 bits, without floating arithmetic. */
    static const uint16_t edge[] = {0, 0x8000, 0x7f80, 0xff80, 0x7fc1, 1};
    return dim < sizeof(edge) / sizeof(*edge) ? edge[dim] :
        (uint16_t)((0x3e00u + ((row * 271u + dim * 37u) & 0x1ffu)) |
                   ((row + dim) & 1u) << 15);
}

static lie_row_reader_info run(int fd, bool expanded) {
    lie_row_reader_options o;
    lie_row_reader_options_init(&o);
    o.descriptor = fd; o.rows = ROWS; o.elements = DIM;
    o.readers = 1; o.io = LIE_ROW_BUFFERED;
    o.cache_bytes = lie_qwen_ngram_cache_budget(o.encoding, DIM, o.cache_bytes, expanded);
    lie_row_reader *r = NULL;
    assert(lie_row_reader_create(&o, &r) == LIE_ROW_OK && r);
    assert(lie_row_reader_admits(r, 2048 * 64));
    const size_t n = sizeof(ids) / sizeof(*ids);
    float output[sizeof(ids) / sizeof(*ids) * DIM];
    for (unsigned pass = 0; pass < 3; ++pass) {
        memset(output, 0xa5, sizeof(output));
        lie_row_ticket ticket;
        assert(lie_row_reader_submit(r, ids, n, output, n * DIM,
                                    LIE_ROW_DEMAND, pass, &ticket) == LIE_ROW_OK);
        lie_row_completion c;
        assert(lie_row_reader_wait(r, ticket, &c) == LIE_ROW_OK);
        assert(c.status == LIE_ROW_OK && c.tag == pass && c.rows == n);
        for (size_t row = 0; row < n; ++row)
            for (unsigned dim = 0; dim < DIM; ++dim) {
                uint32_t actual;
                memcpy(&actual, output + row * DIM + dim, sizeof(actual));
                assert(actual == (uint32_t)encoded(ids[row], dim) << 16);
            }
    }
    lie_row_reader_info info;
    assert(lie_row_reader_describe(r, &info) == LIE_ROW_OK);
    assert(info.active == 0 && info.output_bytes == 0);
    assert(info.peak_owned_bytes <= o.max_owned_bytes);
    assert(lie_row_reader_close(&r, NULL) == LIE_ROW_OK && !r);
    /* A budget shortage must refuse, not silently shrink the candidate. */
    if (expanded) {
        o.max_owned_bytes = info.owned_bytes - 1;
        assert(lie_row_reader_create(&o, &r) == LIE_ROW_LIMIT && !r);
    }
    return info;
}

int main(void) {
    const size_t base = (size_t)8 * 1024 * 1024;
    assert(lie_qwen_ngram_cache_budget(LIE_WEIGHT_ENCODING_BF16, DIM, base, true) == base * 4);
    assert(lie_qwen_ngram_cache_budget(LIE_WEIGHT_ENCODING_BF16, DIM, base, false) == base);
    assert(lie_qwen_ngram_cache_budget(LIE_WEIGHT_ENCODING_IQ4_NL, DIM, base, true) == base);
    assert(lie_qwen_ngram_cache_budget(LIE_WEIGHT_ENCODING_BF16, 128, base, true) == base);
    assert(lie_qwen_ngram_cache_budget(LIE_WEIGHT_ENCODING_BF16, DIM, 0, true) == 0);
    assert(lie_qwen_ngram_cache_budget(LIE_WEIGHT_ENCODING_BF16, DIM, base - 1, true) == base - 1);
    char name[] = "/tmp/lie-row-cache-XXXXXX";
    int fd = mkstemp(name);
    assert(fd >= 0 && unlink(name) == 0);
    assert(ftruncate(fd, (off_t)ROWS * DIM * 2) == 0);
    for (unsigned i = 0; i < 3; ++i) {
        uint16_t row[DIM];
        for (unsigned d = 0; d < DIM; ++d) row[d] = encoded(ids[i], d);
        assert(pwrite(fd, row, sizeof(row), (off_t)ids[i] * sizeof(row)) == sizeof(row));
    }
    lie_row_reader_info control = run(fd, false), candidate = run(fd, true);
    assert(control.read_calls == 7 && candidate.read_calls == 3);
    assert(control.cache_hits == 2 && candidate.cache_hits == 6);
    assert(control.unique_rows == candidate.unique_rows && control.unique_rows == 9);
    assert(candidate.owned_bytes > control.owned_bytes + 15u * 1024u * 1024u);
    assert(close(fd) == 0);
    return 0;
}
