/* SPDX-License-Identifier: MIT */
/* Test-only. Sample a read-only mapping of the original file, never its data.
 * The current prompt's sorted jobs are known only after model admission. */
#include <sys/mman.h>
#include <inttypes.h>

#ifdef G01_SMALL_FILE
#define TABLE_OFFSET UINT64_C(0)
#define TABLE_SIZE (UINT64_C(32055) * 320)
#else
#define TABLE_OFFSET UINT64_C(74879795200)
#define TABLE_SIZE UINT64_C(102400491520)
#endif

static struct {
    unsigned char *view, *initial;
    struct stat identity;
    size_t count;
    uint32_t page[2 * 32055];
    unsigned char bits[2 * 32055];
    uint64_t times[6];
} survey;

void g01_start(int fd) {
    if (fd < 0 || survey.view || sysconf(_SC_PAGESIZE) != PAGE ||
        fstat(fd, &survey.identity) || !S_ISREG(survey.identity.st_mode) ||
        survey.identity.st_uid != geteuid() || survey.identity.st_size < 0 ||
        (uint64_t)survey.identity.st_size < TABLE_OFFSET + TABLE_SIZE) abort();
    survey.view = mmap(NULL, TABLE_SIZE, PROT_NONE, MAP_PRIVATE, fd, TABLE_OFFSET);
    survey.initial = malloc((TABLE_SIZE + PAGE - 1) / PAGE);
    if (!survey.view || survey.view == MAP_FAILED || !survey.initial) abort();
    /* Bound each query. The intervals are observations, not atomic snapshots. */
    survey.times[0] = monotonic_ns();
    for (size_t i = 0; i < TABLE_SIZE; i += 64u << 20) {
        size_t n = TABLE_SIZE - i;
        if (n > (64u << 20)) n = 64u << 20;
        if (mincore(survey.view + i, n, survey.initial + i/PAGE)) abort();
    }
    survey.times[1] = monotonic_ns();
}

static unsigned present(uint32_t index) {
    unsigned char bit;
    if (mincore(survey.view + (size_t)index * PAGE, 1, &bit)) abort();
    return bit & 1u;
}

static void survey_jobs(lie_row_reader *r, request *q) {
    struct stat file;
    if (q->generation != 1) return;
    if (!survey.view || survey.count || fstat(r->fd, &file) ||
        file.st_dev != survey.identity.st_dev || file.st_ino != survey.identity.st_ino ||
        r->info.direct || r->info.row_bytes != 320 || r->options.offset != TABLE_OFFSET ||
        r->options.rows != TABLE_SIZE / 320 || q->job_count != 32055 ||
        q->count != 32768 || q->copy_count != 713) abort();
    survey.times[2] = monotonic_ns();
    for (size_t i = 0; i < q->job_count; ++i) {
        uint64_t offset = (uint64_t)q->jobs[i].row * 320;
        if (offset > TABLE_SIZE - 320 || (i && q->jobs[i-1].row >= q->jobs[i].row)) abort();
        for (uint32_t j = (uint32_t)(offset/PAGE); j <= (offset+319)/PAGE; ++j) {
            if (survey.count && survey.page[survey.count-1] == j) continue;
            size_t k = survey.count++;
            survey.page[k] = j;
            survey.bits[k] = ((survey.initial[j] & 1u) << 2) | (present(j) << 1);
        }
    }
    survey.times[3] = monotonic_ns();
}

void g01_finish(void) {
    if (!survey.count) abort();
    size_t counts[8] = {0};
    uint64_t signature = UINT64_C(14695981039346656037);
    survey.times[4] = monotonic_ns();
    for (size_t i = 0; i < survey.count; ++i) {
        signature = (signature ^ survey.page[i]) * UINT64_C(1099511628211);
        ++counts[survey.bits[i] | present(survey.page[i])];
    }
    survey.times[5] = monotonic_ns();
    fprintf(stderr, "G01_RESIDENCY [%" PRIu64 ",%" PRIu64 ",%zu,%" PRIu64,
            (uint64_t)survey.identity.st_dev, (uint64_t)survey.identity.st_ino,
            survey.count, signature);
    for (size_t i = 0; i < 6; ++i) fprintf(stderr, ",%" PRIu64, survey.times[i]);
    for (size_t i = 0; i < 8; ++i) fprintf(stderr, ",%zu", counts[i]);
    fputs("]\n", stderr);
    free(survey.initial);
    if (munmap(survey.view, TABLE_SIZE)) abort();
}
