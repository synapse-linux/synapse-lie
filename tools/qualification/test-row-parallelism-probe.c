/* SPDX-License-Identifier: MIT */
/* Private CPU fixture: actual C17 workers, bit-exact BF16 rows, duplicates,
 * small demand after large prefetch, cancellation, I/O error and retirement. */
#define _GNU_SOURCE 1
#include "lie/row_reader.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static bool hold, release_reads, interrupt_once;
static unsigned entered;
ssize_t __real_pread(int, void *, size_t, off_t);
ssize_t __wrap_pread(int fd, void *p, size_t n, off_t at) {
    pthread_mutex_lock(&mutex);
    if (interrupt_once) {
        interrupt_once = false;
        pthread_mutex_unlock(&mutex);
        errno = EINTR;
        return -1;
    }
    if (hold) {
        ++entered;
        pthread_cond_broadcast(&changed);
        while (!release_reads) pthread_cond_wait(&changed, &mutex);
    }
    pthread_mutex_unlock(&mutex);
    return __real_pread(fd, p, n, at);
}
static void exact(const float *out, const uint16_t *stored, const uint32_t *ids, size_t n) {
    for (size_t r = 0; r < n; ++r)
        for (size_t d = 0; d < 160; ++d) {
            uint32_t bits;
            memcpy(&bits, out + r * 160 + d, sizeof(bits));
            assert(bits == (uint32_t)stored[ids[r] * 160 + d] << 16);
        }
}
int main(int argc, char **argv) {
    assert(argc == 3);
    const unsigned count = (unsigned)strtoul(argv[1], NULL, 10);
    assert(count == 32 || count == 64);
    assert(!setenv("LIE_DIAG_PLE_READERS", argv[1], 1));
    char path[] = "/tmp/lie-row-parallelism-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0 && !unlink(path));
    const size_t rows = 2048, n = rows + 3;
    uint16_t *data = malloc(rows * 160 * sizeof(*data));
    uint32_t *ids = malloc(n * sizeof(*ids));
    float *out = malloc(n * 160 * sizeof(*out));
    assert(data && ids && out);
    for (size_t i = 0; i < rows * 160; ++i) data[i] = (uint16_t)(0x2000 + i % 0x5000);
    for (size_t i = 0; i < n; ++i) ids[i] = (uint32_t)((i * 73) % rows);
    assert(write(fd, data, rows * 320) == (ssize_t)(rows * 320));
    const int flags = fcntl(fd, F_GETFL);
    const off_t pos = lseek(fd, 0, SEEK_CUR);
    lie_row_reader_options o;
    lie_row_reader_options_init(&o);
    o.descriptor = fd; o.rows = rows; o.elements = 160;
    o.cache_bytes = 0; o.io = LIE_ROW_BUFFERED;
    const lie_row_reader_options original = o;
    lie_row_reader *r = NULL;
    assert(!setenv("LIE_DIAG_PLE_READERS", "65", 1));
    assert(lie_row_reader_create(&o, &r) == LIE_ROW_INVALID && !r);
    assert(!setenv("LIE_DIAG_PLE_READERS", argv[1], 1));
    assert(lie_row_reader_create(&o, &r) == LIE_ROW_OK);
    assert(!memcmp(&original, &o, sizeof(o)));
    assert(fcntl(fd, F_GETFL) == flags && lseek(fd, 0, SEEK_CUR) == pos);
    lie_row_reader_info info;
    assert(lie_row_reader_describe(r, &info) == LIE_ROW_OK && info.readers == count);
    assert(!info.direct && info.row_bytes == 320 && info.owned_bytes <= o.max_owned_bytes);
    lie_row_ticket ticket;
    lie_row_completion c;
    const bool cancel = !strcmp(argv[2], "cancel");
    const bool short_read = !strcmp(argv[2], "short");
    hold = cancel; interrupt_once = !cancel && !short_read;
    if (short_read) assert(!ftruncate(fd, 64));
    assert(lie_row_reader_submit(r, ids, n, out, n * 160, LIE_ROW_PREFETCH, 1, &ticket) == LIE_ROW_OK);
    if (cancel) {
        pthread_mutex_lock(&mutex);
        while (entered < count) pthread_cond_wait(&changed, &mutex);
        pthread_mutex_unlock(&mutex);
        assert(lie_row_reader_cancel(r, ticket) == LIE_ROW_OK);
        pthread_mutex_lock(&mutex);
        release_reads = true;
        pthread_cond_broadcast(&changed);
        pthread_mutex_unlock(&mutex);
    }
    assert(lie_row_reader_wait(r, ticket, &c) == LIE_ROW_OK);
    assert(c.status == (cancel ? LIE_ROW_CANCELLED : short_read ? LIE_ROW_IO : LIE_ROW_OK));
    if (!cancel && !short_read) {
        exact(out, data, ids, n);
        assert(lie_row_reader_submit(r, ids, 16, out, n * 160, LIE_ROW_DEMAND, 2, &ticket) == LIE_ROW_OK);
        assert(lie_row_reader_wait(r, ticket, &c) == LIE_ROW_OK && c.status == LIE_ROW_OK);
        exact(out, data, ids, 16);
    }
    assert(lie_row_reader_close(&r, NULL) == LIE_ROW_OK && !r);
    /* Explicit reader choices are preserved; this is not a generic override. */
    if (short_read) assert(!ftruncate(fd, (off_t)(rows * 320)));
    o.readers = 2;
    assert(lie_row_reader_create(&o, &r) == LIE_ROW_OK);
    assert(lie_row_reader_describe(r, &info) == LIE_ROW_OK && info.readers == 2);
    assert(lie_row_reader_close(&r, NULL) == LIE_ROW_OK && !r);
    assert(!close(fd)); free(data); free(ids); free(out);
    assert(!pthread_cond_destroy(&changed) && !pthread_mutex_destroy(&mutex));
}
