/* SPDX-License-Identifier: MIT */
/* Synthetic sparse file. No model or GPU is used. */
#define _GNU_SOURCE 1
#include "lie/row_reader.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void lie_row_submission_residency(lie_row_reader *, const uint32_t *, size_t, uint64_t);

static bool fail_mincore;
static uintptr_t first_address;
static unsigned queries;

int __wrap_mincore(void *address, size_t bytes, unsigned char *vec) {
    if (fail_mincore) {
        errno = EAGAIN;
        return -1;
    }
    assert(bytes && bytes <= 64 * 4096 && bytes % 4096 == 0);
    if (!queries++) first_address = (uintptr_t)address;
    assert((uintptr_t)address >= first_address);
    size_t page = ((uintptr_t)address - first_address) / 4096;
    for (size_t i = 0; i < bytes / 4096; ++i)
        vec[i] = 0xfe | ((page + i) % 2 == 0);
    return 0;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    fail_mincore = !strcmp(argv[1], "mincore-error");
    bool disabled = !strcmp(argv[1], "disabled");
    bool bad_row = !strcmp(argv[1], "invalid-row");
    char source[] = "/tmp/lie-submission-source-XXXXXX";
    char destination[] = "/tmp/lie-submission-proof-XXXXXX";
    int model = mkstemp(source), placeholder = mkstemp(destination);
    assert(model >= 0 && placeholder >= 0);
    assert(!unlink(source) && !close(placeholder) && !unlink(destination));
    if (disabled)
        assert(!unsetenv("LIE_DIAG_ROW_SUBMISSION_PAGES"));
    else
        assert(!setenv("LIE_DIAG_ROW_SUBMISSION_PAGES", destination, 1));

    lie_row_reader_options options;
    lie_row_reader_options_init(&options);
    options.descriptor = model;
    options.offset = 4096 + 64;
    options.rows = 4096;
    options.elements = 160;
    options.readers = 1;
    options.io = LIE_ROW_BUFFERED;
    assert(!ftruncate(model, (off_t)(options.offset + options.rows * 320)));
    lie_row_reader *reader = NULL;
    assert(lie_row_reader_create(&options, &reader) == LIE_ROW_OK);
    uint32_t ids[] = {2048, 12, 0, 12, 26};
    if (bad_row) ids[4] = options.rows;
    errno = ENOTTY;
    lie_row_submission_residency(reader, ids, sizeof(ids) / sizeof(*ids), 42);
    assert(errno == ENOTTY);
    int error = 0;
    assert(lie_row_reader_close(&reader, &error) == LIE_ROW_OK && !reader && !error);
    assert(!close(model));

    int evidence = open(destination, O_RDONLY);
    if (disabled || fail_mincore || bad_row) {
        assert(evidence < 0 && errno == ENOENT && !queries);
        return 0;
    }
    assert(evidence >= 0 && queries == 2);
    uint64_t words[12];
    assert(read(evidence, words, sizeof(words)) == sizeof(words));
    assert(words[0] == UINT64_C(0x003150535252494c) && words[1] == 1 && words[2] == 42);
    assert(words[3] == 5 && words[4] == 4 && words[5] == 3 && words[6] && words[7] >= words[6]);
    const uint64_t present = UINT64_C(1) << 63;
    assert(words[8] == present && words[9] == 1 && words[10] == (present | 2) &&
           words[11] == (present | 160));
    unsigned char trailing;
    assert(read(evidence, &trailing, 1) == 0 && !close(evidence) && !unlink(destination));
    return 0;
}
