/* SPDX-License-Identifier: MIT */
/* Synthetic forwarding/lifetime/error fixture. No HIP, GPU or model work. */
#define _POSIX_C_SOURCE 200809L
#include "prefill-boundary-probe.h"
#include "lie/qwen_preparation.h"
#include <rocprofiler-sdk-roctx/roctx.h>
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

lie_status __wrap_lie_qwen_preparation_submit(lie_qwen_preparation *,
    const lie_qwen_preparation_sequence *, uint32_t, const int32_t *, size_t,
    const int32_t *, size_t, uint64_t *, lie_error *);
lie_status __wrap_lie_sequence_prefill(lie_sequence *, const int32_t *, size_t,
                                      lie_error *);
static int identity;
static lie_qwen_preparation *owner = (lie_qwen_preparation *)&identity;
static lie_sequence *sequence = (lie_sequence *)&identity;
static const lie_qwen_preparation_sequence binding = {17, 19, 23, 29};
static int32_t history[16], tokens[2048];
static atomic_uint submits, prefills;
static unsigned resumes, pauses, starts, stops, main_calls;
static unsigned expected_resumes, expected_starts, expected_stops;
static lie_status submit_status = LIE_OK, forward_status = LIE_OK;
static bool zero_ticket, null_ticket, profiler_failure;
static int case_number;
static char labels[64][80];
static uint64_t ranges[64];

int roctxProfilerResume(roctx_thread_id_t tid) {
    assert(tid == 0); ++resumes; errno = EDOM;
    return profiler_failure ? 1 : 0;
}
int roctxProfilerPause(roctx_thread_id_t tid) {
    assert(tid == 0); ++pauses; errno = EDOM;
    return profiler_failure ? 1 : 0;
}
roctx_range_id_t roctxRangeStartA(const char *message) {
    assert(starts < 64);
    assert(snprintf(labels[starts], 80, "%s", message) > 0);
    /* Zero is a valid opaque range identifier too. */
    ranges[starts] = starts * 13;
    errno = EDOM;
    return ranges[starts++];
}
void roctxRangeStop(roctx_range_id_t range) {
    assert(stops < starts && range == ranges[stops]); ++stops; errno = EDOM;
}
lie_status __real_lie_qwen_preparation_submit(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint32_t begin, const int32_t *h,
    size_t h_count, const int32_t *t, size_t rows, uint64_t *ticket,
    lie_error *error) {
    assert(p == owner && s == &binding && h == history && h_count == 16);
    assert(t == tokens && error && rows == (case_number == 9 ? 1024 : 2048));
    (void)begin;
    assert(errno == E2BIG);
    atomic_fetch_add(&submits, 1);
    if (submit_status == LIE_OK && ticket) *ticket = zero_ticket ? 0 : 31337;
    snprintf(error->message, sizeof(error->message), "submit witness");
    errno = ERANGE;
    return submit_status;
}
lie_status __real_lie_sequence_prefill(lie_sequence *s, const int32_t *t,
                                      size_t total, lie_error *error) {
    assert(s == sequence && t == tokens && error && total > 0);
    assert(errno == E2BIG); atomic_fetch_add(&prefills, 1);
    snprintf(error->message, sizeof(error->message), "forward witness");
    errno = EILSEQ;
    return forward_status;
}
static void prepare(uint32_t frontier) {
    uint64_t ticket = 99;
    lie_error error = {0};
    size_t rows = case_number == 9 ? 1024 : 2048;
    errno = E2BIG;
    lie_status rc = __wrap_lie_qwen_preparation_submit(owner, &binding,
        frontier - (uint32_t)rows, history, 16, tokens, rows,
        null_ticket ? NULL : &ticket, &error);
    assert(rc == submit_status && errno == ERANGE);
    assert(!strcmp(error.message, "submit witness"));
    assert(ticket == (submit_status == LIE_OK && !null_ticket ?
                      zero_ticket ? 0 : 31337 : 99));
}
static void forward(uint32_t frontier) {
    lie_error error = {0};
    errno = E2BIG;
    assert(__wrap_lie_sequence_prefill(sequence, tokens, frontier, &error) == forward_status);
    assert(errno == EILSEQ);
    assert(!strcmp(error.message, "forward witness"));
}
static void *other_owner(void *unused) { (void)unused; prepare(8192); return NULL; }
static int client(int argc, char **argv) {
    assert(argc == 2 && !strcmp(argv[1], "witness")); ++main_calls;
    switch (case_number) {
    case 0: prepare(2048); forward(2048); return 17; /* default-off passthrough */
    case 1: {
        const uint32_t all[] = {2048,4096,8192,65536,131072,196608,229376,249856,262144,264192};
        for (unsigned i = 0; i < sizeof(all)/sizeof(*all); ++i) { prepare(all[i]); forward(all[i]); }
        expected_resumes = expected_starts = expected_stops = 8;
        return 0;
    }
    case 2: submit_status = LIE_CANCELLED; prepare(2048); break;
    case 3: submit_status = LIE_RESOURCE_LIMIT; prepare(2048); break;
    case 4: forward_status = LIE_CANCELLED; prepare(2048); forward(2048); break;
    case 5: prepare(2048); forward(4096); break; /* mismatched physical prefix */
    case 6: prepare(2048); prepare(8192); forward(2048); break;
    case 7: { /* Another C1 owner must forward unchanged, but poison evidence. */
        prepare(2048); pthread_t worker;
        assert(!pthread_create(&worker, NULL, other_owner, NULL));
        assert(!pthread_join(worker, NULL)); forward(2048); break;
    }
    case 8: prepare(2048); return 0; /* incomplete lifetime */
    case 9: prepare(2048); forward(2048); break; /* wrong PP geometry */
    case 10: zero_ticket = true; prepare(2048); break;
    case 11: null_ticket = true; prepare(2048); break;
    case 12: profiler_failure = true; prepare(2048); forward(2048); break;
    case 13: forward(2048); return 0; /* missing preparation owner */
    case 14: /* Test build has capacity64; forwarding must survive overflow. */
        for (unsigned i = 1; i <= 23; ++i) { prepare(i * 2048); forward(i * 2048); }
        return 0;
    case 15: prepare(2048); forward(2048); errno = ENOTTY; return 23;
    case 16: /* Accepted owner is not reentrant. */
        assert(lie_diag_prefill_run(argc, argv, client) == 1);
        prepare(2048); forward(2048); break;
    default: abort();
    }
    expected_resumes = expected_starts = expected_stops = 1;
    return 0;
}
static int forbidden_main(int argc, char **argv) {
    (void)argc; (void)argv; abort();
}
static void read_report(const char *path, bool passed, unsigned records) {
    FILE *f = fopen(path, "rb"); assert(f);
    char *data = calloc(65536, 1); assert(data);
    size_t n = fread(data, 1, 65535, f); assert(n > 0 && !ferror(f) && feof(f));
    assert(!fclose(f));
    assert(strstr(data, "\"performance_assessed\":false"));
    assert(strstr(data, passed ? "\"passed\":true" : "\"passed\":false"));
    unsigned got = 0;
    for (char *at = data; (at = strstr(at, "\"event\":\"boundary\"")); ++at) ++got;
    assert(got == records);
    free(data);
}
static void scenario(const char *root, int number) {
    case_number = number;
    char path[4096]; assert(snprintf(path, sizeof(path), "%s/case-%d.jsonl", root, number) > 0);
    char *argv[] = {"fixture", "witness", NULL};
    assert(lie_diag_prefill_run(2, argv, NULL) == 1);
    if (!number) {
        assert(!unsetenv("LIE_DIAG_PREFILL_BOUNDARIES"));
        assert(lie_diag_prefill_run(2, argv, client) == 17);
        assert(main_calls == 1 && submits == 1 && prefills == 1);
        assert(!resumes && !pauses && !starts && !stops && access(path, F_OK));
        return;
    }
    assert(!setenv("LIE_DIAG_PREFILL_BOUNDARIES", path, 1));
    int rc = lie_diag_prefill_run(2, argv, client);
    assert(main_calls == 1);
    bool good = number <= 4 || number == 15 || number == 16;
    assert(rc == (number == 15 ? 23 : good ? 0 : 1));
    if (number == 15) assert(errno == ENOTTY);
    if (number == 1) {
        assert(submits == 10 && prefills == 10 && pauses == 13);
        static const char *expected[] = {"2048","8192","65536","131072","196608","229376","249856","262144"};
        for (unsigned i = 0; i < 8; ++i) { char label[80];
            snprintf(label, sizeof(label), "lie.prefill.prepared/%s", expected[i]);
            assert(!strcmp(label, labels[i])); }
    }
    if (number != 8 && number != 13 && number != 14 && number != 15)
        assert(resumes == expected_resumes && starts == expected_starts && stops == expected_stops);
    if (number == 7 || number == 6) assert(submits == 2 && prefills == 1);
    if (number == 14) assert(submits == 23 && prefills == 23);
    unsigned records = number == 1 ? 30 : number == 8 ? 1 :
        number == 13 ? 0 : number == 14 ? 64 :
        (number == 2 || number == 3 || number == 10 || number == 11) ? 2 : 3;
    read_report(path, good, records);
    struct stat before, after; assert(!stat(path, &before));
    assert(lie_diag_prefill_run(2, argv, forbidden_main) == 1);
    assert(!stat(path, &after) && before.st_size == after.st_size && before.st_ino == after.st_ino);
}
int main(int argc, char **argv) {
    assert(argc == 2);
    for (int number = 0; number <= 16; ++number) {
        pid_t pid = fork(); assert(pid >= 0);
        if (!pid) { scenario(argv[1], number); exit(0); }
        int status = 0; assert(waitpid(pid, &status, 0) == pid);
        if (!WIFEXITED(status) || WEXITSTATUS(status)) {
            fprintf(stderr, "CPU boundary case %d failed: status=%d\n", number, status); return 1;
        }
    }
    char link[4096]; assert(snprintf(link, sizeof(link), "%s/symlink.jsonl", argv[1]) > 0);
    assert(!symlink("case-1.jsonl", link));
    assert(!setenv("LIE_DIAG_PREFILL_BOUNDARIES", link, 1));
    assert(lie_diag_prefill_run(0, NULL, forbidden_main) == 1);
    assert(!setenv("LIE_DIAG_PREFILL_BOUNDARIES", "relative.jsonl", 1));
    assert(lie_diag_prefill_run(0, NULL, forbidden_main) == 1);
    puts("CPU-only prefill boundary observer: 19 forwarding/lifetime/error scenarios passed");
    return 0;
}
