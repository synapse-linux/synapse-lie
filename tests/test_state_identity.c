/* SPDX-License-Identifier: MIT */
/* Bound descriptor and byte-count tests. No inference or model files. */
#define _GNU_SOURCE
#include "lie/store.h"
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int tracked[2] = {-1, -1}, replace_second = -1;
static size_t read_bytes[2];

ssize_t __real_pread(int, void *, size_t, off_t);
ssize_t __wrap_pread(int fd, void *data, size_t count, off_t offset) {
    ssize_t n = __real_pread(fd, data, count, offset);
    for (unsigned i = 0; i < 2; ++i)
        if (fd == tracked[i] && n > 0) read_bytes[i] += (size_t)n;
    if (fd == tracked[0] && n > 0 && replace_second >= 0) {
        assert(dup2(replace_second, tracked[1]) == tracked[1]);
        replace_second = -1;
    }
    return n;
}

static lie_state_identity identity(int a, int b, const char *policy, size_t expected) {
    lie_state_identity value;
    tracked[0] = a;
    tracked[1] = b;
    read_bytes[0] = read_bytes[1] = 0;
    assert(lie_state_identity_files(tracked, b < 0 ? 1 : 2, policy, &value, NULL) == LIE_OK);
    fprintf(stderr, "weight bytes %zu + %zu, expected %zu\n", read_bytes[0], read_bytes[1], expected);
    assert(read_bytes[0] + read_bytes[1] == expected);
    return value;
}

/* A single executable can select different prefill arithmetic on restart.
 * The descriptors and provider policy text remain identical in this test. */
static void check_prefill_identity(int a, int b, size_t size) {
    static const char *const keys[] = {
        "LIE_DIAG_QWEN_Q4_AUTO_PREFILL", "LIE_QWEN_Q4_DEFER_RESIDUAL",
        "LIE_DIAG_QWEN_Q4_PREFILL_20K", "LIE_DIAG_QWEN_Q4_MTP_LATE_PREFILL",
        "LIE_DIAG_QWEN_Q4_C8_F32_PREFILL",
        "LIE_QWEN_Q4_MXFP4_WIDE_DOWN", "LIE_QWEN_Q4_WIDE_MIXED_TILES",
        "LIE_QWEN_Q4_WIDE_PAIR", "LIE_QWEN_GDN_PREFILL_FUSED",
        "LIE_DIAG_QWEN_MIXED_GATE_ORDER", "LIE_DIAG_QWEN_Q4_LATE_RESIDUAL",
        "LIE_DIAG_QWEN_LATE_GDN_PANEL16", "LIE_DIAG_QWEN_GDN_SSM_PANEL16",
        "LIE_QWEN_GDN_WINDOW8"
    };
    for (size_t i = 0; i < sizeof(keys)/sizeof(*keys); ++i) assert(!unsetenv(keys[i]));
    lie_state_identity base = identity(a, b, "policy", size);
    for (size_t i = 0; i < sizeof(keys)/sizeof(*keys); ++i) {
        assert(!setenv(keys[i], "0", 1));
        lie_state_identity off = identity(a, b, "policy", size);
        assert(!setenv(keys[i], "1", 1));
        lie_state_identity on = identity(a, b, "policy", size);
        assert(memcmp(&off, &on, sizeof(off)) && memcmp(&base, &off, sizeof(off)) &&
               memcmp(&base, &on, sizeof(on)));
        assert(!unsetenv(keys[i]));
    }
    assert(!setenv("LIE_DIAG_QWEN_MIXED_GATE_ORDER_EXTRA", "1", 1));
    lie_state_identity restored = identity(a, b, "policy", size);
    assert(!memcmp(&restored, &base, sizeof(restored)));
    assert(!unsetenv("LIE_DIAG_QWEN_MIXED_GATE_ORDER_EXTRA"));
}

int main(void) {
    char first[] = "target-XXXXXX", other[] = "sidecar-XXXXXX";
    int a = mkstemp(first), side = mkstemp(other);
    int b = open(first, O_RDONLY | O_CLOEXEC);
    int write_only = open(first, O_WRONLY | O_CLOEXEC);
    assert(a >= 0 && side >= 0 && b >= 0 && write_only >= 0);
    const off_t size = 1024 * 1024 + 17;
    assert(ftruncate(a, size) == 0 && ftruncate(side, size) == 0);
    assert(lseek(a, 123, SEEK_SET) == 123);
    check_prefill_identity(a, -1, size);
    check_prefill_identity(a, b, size);
    lie_state_identity pair = identity(a, b, "policy", size);
    lie_state_identity reversed = identity(b, a, "policy", size);
    assert(!memcmp(&pair, &reversed, sizeof(pair)));
    assert(lseek(a, 0, SEEK_CUR) == 123 && lseek(b, 0, SEEK_CUR) == 0);
    lie_state_identity single = identity(a, -1, "policy", size);
    lie_state_identity two = identity(a, side, "policy", 2 * size);
    lie_state_identity policy = identity(a, b, "other", size);
    assert(memcmp(&single, &pair, sizeof(pair)) && memcmp(&two, &pair, sizeof(pair)));
    assert(memcmp(&policy, &pair, sizeof(pair)));
    assert(pwrite(a, "x", 1, size - 1) == 1);
    lie_state_identity changed = identity(a, b, "policy", size);
    assert(memcmp(&pair, &changed, sizeof(pair)));
    lie_state_identity forward = identity(a, side, "policy", 2 * size);
    lie_state_identity backward = identity(side, a, "policy", 2 * size);
    assert(memcmp(&forward, &backward, sizeof(forward)));
    int bad[] = {a, write_only};
    assert(lie_state_identity_files(bad, 2, "policy", &changed, NULL) == LIE_INVALID);
    tracked[0] = a;
    tracked[1] = b;
    replace_second = side;
    assert(lie_state_identity_files(tracked, 2, "policy", &changed, NULL) == LIE_INVALID);
    assert(replace_second < 0);
    int path_only = open(first, O_PATH | O_CLOEXEC);
    assert(path_only >= 0 && ftruncate(a, 0) == 0);
    int unreadable[][2] = {{a, write_only}, {write_only, a}, {a, path_only}, {path_only, a}};
    for (size_t i = 0; i < sizeof(unreadable) / sizeof(unreadable[0]); ++i)
        assert(lie_state_identity_files(unreadable[i], 2, "policy", &changed, NULL) == LIE_INVALID);
    assert(!close(path_only));
    assert(!close(a) && !close(b) && !close(side) && !close(write_only));
    assert(!unlink(first) && !unlink(other));
    puts("Bound SSD identity and single-pass shared pair PASS");
    return 0;
}
