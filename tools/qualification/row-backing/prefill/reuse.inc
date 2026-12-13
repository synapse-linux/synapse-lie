/* SPDX-License-Identifier: MIT */
/* Included only by the private Halo Q4 C1 comparator. The sealed alternate
 * must already exist and match this exact immutable source range. */
#include "lie/row_backing.h"
#include <inttypes.h>
#include <sys/mman.h>

#ifdef G01_SMALL_FIXTURE
#define SOURCE_START UINT64_C(4096)
#define TABLE_ROWS UINT64_C(32768)
#else
#define SOURCE_START UINT64_C(74879795200)
#define TABLE_ROWS UINT64_C(320001536)
#endif
#define SOURCE_BYTES (TABLE_ROWS * 320)

typedef struct {
    unsigned char *view;
    lie_backing_result backing;
    uint64_t original, alternate, bypass;
} pp_storage;

static int pp_close(pp_storage *p) {
    if (p->view) {
        if (munmap(p->view, SOURCE_BYTES)) return errno;
        p->view = NULL;
    }
    if (p->backing.reused && p->backing.descriptor >= 0) {
        if (lie_backing_close(&p->backing) != LIE_BACKING_OK) return EIO;
        fprintf(stderr, "G01_PP_STORAGE [%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]\n",
                p->original, p->alternate, p->bypass);
    }
    return 0;
}

static bool pp_open(pp_storage *p, const lie_row_reader_options *o, int fd, bool direct) {
    const char *path = getenv("G01_PP_REUSE_DIRECTORY");
    if (!path) return true;
    if (*path != '/' || direct || o->io != LIE_ROW_BUFFERED ||
        o->encoding != LIE_WEIGHT_ENCODING_BF16 || o->elements != 160 ||
        o->offset != SOURCE_START || o->rows != TABLE_ROWS || sysconf(_SC_PAGESIZE) != 4096)
        return false;
    int dir = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_DIRECTORY);
    if (dir < 0) return false;
    struct timespec ts;
    bool ok = !clock_gettime(CLOCK_MONOTONIC, &ts);
    if (ok) {
        lie_backing_options request = {
            .directory_fd = dir, .source_fd = fd, .offset = SOURCE_START,
            .length = SOURCE_BYTES, .maximum_bytes = SOURCE_BYTES, .allow_create = false,
            .deadline_ns = ((uint64_t)ts.tv_sec + 5) * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec
        };
        p->backing.descriptor = -1;
        ok = lie_backing_open(&request, &p->backing) == LIE_BACKING_OK;
    }
    if (close(dir) || !ok || !p->backing.reused || p->backing.copy_ns ||
        p->backing.verify_ns || p->backing.bytes != SOURCE_BYTES) return false;
    void *view = mmap(NULL, SOURCE_BYTES, PROT_NONE, MAP_PRIVATE, fd, SOURCE_START);
    if (view == MAP_FAILED) return false;
    p->view = view;
    return true;
}

/* Return the descriptor and file offset together. Retry the same source
 * after EINTR or partial progress. The original C reader still performs
 * end-of-file checks, numerical conversion, publication and accounting. */
static int pp_select(const pp_storage *p, int original, bool prefill,
                     uint64_t *at, uint64_t *hits, uint64_t *misses) {
    if (!p->view || !prefill) return original;
    if (*at < SOURCE_START || *at - SOURCE_START > SOURCE_BYTES - 320) {
        errno = EINVAL;
        return -1;
    }
    uint64_t row = *at - SOURCE_START;
    uint64_t start = row / 4096 * 4096;
    size_t bytes = (size_t)(row-start) + 320;
    unsigned char mask[2] = {0, 0};
    if (mincore(p->view + start, bytes, mask)) return -1;
    if ((mask[0] & 1u) && (bytes <= 4096 || (mask[1] & 1u))) {
        ++*hits;
        return original;
    }
    ++*misses;
    *at = row;
    return p->backing.descriptor;
}
