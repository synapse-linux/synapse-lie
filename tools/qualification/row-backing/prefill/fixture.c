/* SPDX-License-Identifier: MIT */
/* CPU-only, synthetic BF16. The harness supplies a fresh temporary directory. */
#define _GNU_SOURCE
#include "lie/row_backing.h"
#include "lie/row_reader.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { ROWS = 32768, WIDTH = 160, START = 4096, BYTES = ROWS*WIDTH*2 };
enum probe { OFF, REAL, SPLIT, MISSING, ERROR };
static enum probe policy;
static atomic_uint primary_reads, other_reads, attempts;
static ino_t original, alternate;
static bool audit;

int __real_mincore(void *, size_t, unsigned char *);
int __wrap_mincore(void *p, size_t n, unsigned char *v) {
    if (policy == REAL) return __real_mincore(p, n, v);
    assert(policy != OFF && n <= 4096+320);
    if (policy == ERROR) {
        errno = EIO;
        return -1;
    }
    v[0] = policy == SPLIT;
    if (n > 4096) v[1] = 0;
    return 0;
}

ssize_t __real_pread(int, void *, size_t, off_t);
ssize_t __wrap_pread(int fd, void *p, size_t n, off_t off) {
    if (audit && policy != REAL && policy != OFF) {
        struct stat st;
        assert(!fstat(fd, &st));
        if (st.st_ino == original) {
            assert(off >= START);
            ++primary_reads;
        } else {
            assert(st.st_ino == alternate);
            unsigned attempt = atomic_fetch_add(&attempts, 1);
            if (!attempt) {
                errno = EINTR;
                return -1;
            }
            if (attempt == 1) n = 7;
            ++other_reads;
        }
    }
    return __real_pread(fd, p, n, off);
}

static uint16_t pattern(unsigned row, unsigned col) {
    unsigned lane = col % 3;
    return (uint16_t)(0x3f80 + ((row >> (lane*7)) + col) % 128);
}

static uint64_t now(void) {
    struct timespec t;
    assert(!clock_gettime(CLOCK_MONOTONIC, &t));
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

static uint64_t gather(lie_row_reader *r, float *output, const uint32_t *ids,
                       size_t count, lie_row_priority priority) {
    lie_row_ticket ticket;
    lie_row_completion done;
    assert(lie_row_reader_submit(r, ids, count, output, count*WIDTH, priority, 9, &ticket) == LIE_ROW_OK);
    assert(lie_row_reader_wait(r, ticket, &done) == LIE_ROW_OK);
    if (policy == ERROR) {
        assert(done.status == LIE_ROW_IO && done.io_errno == EIO);
        return 0;
    }
    assert(done.status == LIE_ROW_OK && done.rows == count);
    for (size_t i = 0; i < count; ++i)
        for (unsigned j = 0; j < WIDTH; ++j) {
            uint32_t bits;
            memcpy(&bits, output + i*WIDTH + j, sizeof bits);
            assert(bits == ((uint32_t)pattern(ids[i], j) << 16));
        }
    return done.ready_ns - done.submitted_ns;
}

int main(int argc, char **argv) {
    assert(argc == 2 && !chdir(argv[1]));
    int dir = open(".", O_DIRECTORY | O_RDONLY | O_CLOEXEC);
    int w = open("rows", O_CREAT | O_WRONLY | O_EXCL | O_CLOEXEC, 0600);
    assert(dir >= 0 && w >= 0 && lseek(w, START, SEEK_SET) == START);
    uint32_t *ids = malloc(ROWS*sizeof(*ids));
    float *output = malloc(ROWS*WIDTH*sizeof(*output));
    assert(ids && output);
    for (unsigned i = 0; i < ROWS; ++i) {
        ids[i] = (i * 569 + 97) % ROWS;
        uint16_t row[WIDTH];
        for (unsigned j = 0; j < WIDTH; ++j) row[j] = pattern(i,j);
        assert(write(w, row, sizeof row) == sizeof row);
    }
    assert(!close(w));
    int fd = open("rows", O_RDONLY | O_CLOEXEC);
    struct stat s;
    assert(fd >= 0 && !fstat(fd, &s));
    original = s.st_ino;
    lie_row_reader_options opts;
    lie_row_reader_options_init(&opts);
    opts.descriptor = fd;
    opts.offset = START;
    opts.rows = ROWS;
    opts.elements = WIDTH;
    opts.cache_bytes = 0;
    opts.readers = 8;
    opts.io = LIE_ROW_BUFFERED;
    lie_row_reader *r = NULL;
    const char *key = "G01_PP_REUSE_DIRECTORY";
    assert(!setenv(key, argv[1], 1));
    assert(lie_row_reader_create(&opts, &r) == LIE_ROW_IO && !r);
    lie_backing_options build = {.source_fd=fd, .directory_fd=dir, .offset=START, .length=BYTES,
        .maximum_bytes=BYTES, .deadline_ns=now()+UINT64_C(10000000000), .allow_create=true};
    lie_backing_result ready = {.descriptor=-1};
    assert(lie_backing_open(&build,&ready) == LIE_BACKING_OK && !ready.reused);
    assert(!fstat(ready.descriptor, &s));
    alternate = s.st_ino;
    assert(alternate != original && lie_backing_close(&ready) == LIE_BACKING_OK);
    const enum probe modes[] = {OFF, REAL, REAL, OFF, SPLIT, MISSING, ERROR};
    for (size_t k = 0; k < sizeof modes/sizeof *modes; ++k) {
        policy = modes[k];
        assert(!(policy == OFF ? unsetenv(key) : setenv(key, argv[1], 1)));
        assert(lie_row_reader_create(&opts, &r) == LIE_ROW_OK);
        attempts = 0;
        primary_reads = 0;
        other_reads = 0;
        audit = true;
        uint64_t duration = gather(r, output, ids, ROWS, LIE_ROW_PREFETCH);
        if (policy == MISSING || policy == SPLIT) {
            unsigned count = policy == SPLIT ? 2048 : ROWS;
            assert(primary_reads == ROWS-count && other_reads == count+1);
            gather(r, output, ids, 16, LIE_ROW_DEMAND);
            gather(r, output, ids, 48, LIE_ROW_PREFETCH);
            gather(r, output, ids, ROWS, LIE_ROW_DEMAND);
            assert(primary_reads == ROWS-count+64+ROWS && other_reads == count+1);
        }
        assert(lie_row_reader_close(&r, NULL) == LIE_ROW_OK && !r);
        audit = false;
        printf("mode=%d gather_ns=%" PRIu64 "\n", (int)policy, duration);
    }
    assert(!close(dir) && !close(fd));
    free(ids);
    free(output);
    return 0;
}
