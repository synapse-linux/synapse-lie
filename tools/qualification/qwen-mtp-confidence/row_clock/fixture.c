/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/row_reader.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

enum { WIDTH = 160, ROWS = 32055, PROMPT = 32768, CALLS = 128 };

int main(void) {
    FILE *f = tmpfile();
    assert(f);
    for (unsigned i = 0; i < ROWS; ++i) {
        uint16_t encoded[WIDTH];
        for (unsigned j = 0; j < WIDTH; ++j)
            encoded[j] = (i+j)%2 ? 0x3f80 : 0x4000;
        assert(fwrite(encoded, sizeof(encoded), 1, f) == 1);
    }
    assert(fflush(f) == 0);
    lie_row_reader_options opts;
    lie_row_reader_options_init(&opts);
    opts.descriptor = fileno(f);
    opts.io = LIE_ROW_BUFFERED;
    opts.elements = WIDTH;
    opts.rows = ROWS;
    opts.cache_bytes = 0;
    opts.readers = 8;
    lie_row_reader *reader = NULL;
    assert(lie_row_reader_create(&opts, &reader) == LIE_ROW_OK);
    float *out = malloc(PROMPT * WIDTH * sizeof *out);
    uint32_t *ids = malloc(PROMPT * sizeof *ids);
    assert(out && ids);
    for (unsigned k = 0; k <= CALLS; ++k) {
        size_t rows = k == 0 ? PROMPT : 16;
        for (size_t i = 0; i < rows; ++i)
            ids[i] = (uint32_t)((k + ROWS - 1 - i%ROWS)%ROWS);
        lie_row_ticket ticket;
        assert(lie_row_reader_submit(reader, ids, rows, out, rows * WIDTH, LIE_ROW_DEMAND,
                                     k+1, &ticket) == LIE_ROW_OK);
        lie_row_completion c;
        assert(lie_row_reader_wait(reader, ticket, &c) == LIE_ROW_OK);
        assert(c.status == LIE_ROW_OK && c.rows == rows && c.tag == k+1);
        for (size_t i = 0; i < rows; ++i)
            for (unsigned j = 0; j < WIDTH; ++j)
                assert(out[i*WIDTH+j] == ((ids[i]+j)%2 ? 1.f : 2.f));
    }
    assert(lie_row_reader_close(&reader, NULL) == LIE_ROW_OK && !reader);
    free(out);
    free(ids);
    assert(fclose(f) == 0);
    return 0;
}
