/* SPDX-License-Identifier: MIT */
/* Test the observation boundary with a private file and synthetic counters. */
#define _GNU_SOURCE
#include <assert.h>
#include <unistd.h>
#include "startup.c"

static unsigned stages;
static int token;
static bool fail_stage;

int __real_posix_fadvise(int fd, off_t start, off_t size, int hint) {
    (void)fd; (void)start; (void)size; (void)hint;
    return EINVAL;
}
int __real_posix_madvise(void *p, size_t n, int advice) {
    (void)p; (void)n; (void)advice;
    return EINVAL;
}
int __real_madvise(void *p, size_t n, int advice) {
    (void)p; (void)n; (void)advice;
    return -1;
}
uint32_t __real_hipMalloc(void **p, size_t n) { (void)p; return n > 1024; }
uint32_t __real_hipHostMalloc(void **p, size_t n, unsigned flags) {
    (void)p; (void)n;
    return flags;
}
lie_status __real_lie_weight_upload_finish(lie_weight_upload *p, lie_error *e) {
    (void)p; (void)e;
    return LIE_OK;
}
lie_status __real_lie_sequence_create(lie_model *m, lie_sequence **s, lie_error *e) {
    (void)m; (void)s; (void)e;
    return LIE_OK;
}
lie_status __real_lie_qwen_model_construct(lie_qwen_build_step step, void *owner,
                                          lie_qwen_build_stage *failed) {
    return lie_qwen_model_construct(step, owner, failed);
}
static lie_status perform(void *p, lie_qwen_build_stage s) {
    assert(p == &token && (unsigned)s == stages++);
    if (s == LIE_QWEN_BUILD_DEVICE) {
        if (fail_stage) return LIE_BACKEND_FAILED;
        assert(!__wrap_hipMalloc(NULL, 64) && __wrap_hipMalloc(NULL, 1025));
        assert(!__wrap_hipHostMalloc(NULL, 16, 0) && __wrap_hipHostMalloc(NULL, 17, 1));
        assert(__wrap_lie_weight_upload_finish(NULL, NULL) == LIE_OK);
    }
    return LIE_OK;
}

int main(void) {
    FILE *f = tmpfile();
    assert(f && !ftruncate(fileno(f), 4*PAGE_BYTES));
    struct stat identity;
    assert(!fstat(fileno(f), &identity));
    unsigned char *view = mmap(NULL, 4*PAGE_BYTES, PROT_NONE, MAP_PRIVATE, fileno(f), 0);
    assert(view != MAP_FAILED);
    const unsigned char initial[] = {0, 0, 0, 0};
    g01_startup_init(view, &identity, initial);
    assert(__wrap_posix_fadvise(fileno(f), 0, PAGE_BYTES, POSIX_FADV_DONTNEED) == EINVAL);
    assert(__wrap_posix_fadvise(fileno(f), PLE_START-1, 2, POSIX_FADV_RANDOM) == EINVAL);
    assert(__wrap_posix_fadvise(fileno(f), PLE_START, 0, POSIX_FADV_DONTNEED) == EINVAL);
    assert(__wrap_posix_fadvise(fileno(f), PLE_END, 0, POSIX_FADV_DONTNEED) == EINVAL);
    assert(__wrap_madvise(view, 1, MADV_COLD) == -1);
    assert(__wrap_posix_madvise(view, 1, POSIX_MADV_DONTNEED) == EINVAL);
    assert(calls == 4 && overlap == 2 && discard == 1 && memory_drop == 2);
    lie_qwen_build_stage failed;
    fail_stage = true;
    assert(__wrap_lie_qwen_model_construct(perform, &token, &failed) == LIE_BACKEND_FAILED);
    assert(failed == LIE_QWEN_BUILD_DEVICE && stages == (unsigned)failed+1);
    stages = 0;
    fail_stage = false;
    assert(__wrap_lie_qwen_model_construct(perform, &token, &failed) == LIE_OK);
    assert(stages == LIE_QWEN_BUILD_STAGE_COUNT && failed == LIE_QWEN_BUILD_STAGE_COUNT);
    assert(__wrap_lie_sequence_create(NULL, NULL, NULL) == LIE_OK);
    unsigned char bits[] = {2, 0};
    g01_startup_issue(2, indices, bits);
    assert(!enabled && device == 64 && host == 16 && run.number == 9);
    assert(!__wrap_hipMalloc(NULL, 512) && device == 64);
    assert(!munmap(view, 4*PAGE_BYTES) && !fclose(f));
    return 0;
}
