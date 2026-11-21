/* SPDX-License-Identifier: MIT */
/* Diagnostic executable. Replace two measured cache rows only in this process,
 * after the penultimate singleton has written them. Keep the last forward and
 * its activation observer unchanged. The self-control takes the same barriers. */
#define _POSIX_C_SOURCE 200809L
#include "reference_activation_trace.h"
#include "reference_gdn_boundary.h"
#ifdef LIE_QUAL_MATCH_CURRENT_INPUT
#include "reference_row_transfer.h"
#endif
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { PREVIOUS = 5366, LAST = 5367 };
struct payload { float *expected, *replacement; size_t count; bool applied; };
static struct {
    struct payload state, conv;
    lie_qual_gdn_boundary before;
    bool enabled, in_previous, failed;
} transfer;

bool __real_lie_qual_reference_trace_batch(lie_qual_reference_trace *, uint64_t, uint64_t);
bool __real_lie_qual_reference_trace_callback(struct ggml_tensor *, bool, void *);
int __real_main(int, char **);

bool __wrap_lie_qual_reference_trace_batch(lie_qual_reference_trace *t, uint64_t start, uint64_t count) {
    if (!__real_lie_qual_reference_trace_batch(t, start, count)) return false;
    transfer.in_previous = transfer.enabled && start == PREVIOUS && count == 1 &&
        t->sink && t->sink->geometry.position == LAST;
    if (transfer.enabled && start == LAST && !(transfer.state.applied && transfer.conv.applied))
        return false;
    return !transfer.failed;
}

bool __wrap_lie_qual_reference_trace_callback(struct ggml_tensor *tensor, bool ask, void *opaque) {
    if (!transfer.in_previous) {
#ifdef LIE_QUAL_MATCH_CURRENT_INPUT
        return lie_qual_row_transfer_observe(tensor, ask, opaque);
#else
        return __real_lie_qual_reference_trace_callback(tensor, ask, opaque);
#endif
    }
    lie_qual_reference_trace *trace = opaque;
    float *old_state = transfer.before.state;
    bool selected;
    if (!trace || !trace->sink || trace->active || trace->failed || trace->batch_rows != 1 ||
        trace->sink->geometry.position != LAST || transfer.failed ||
        !lie_qual_observe_gdn_boundary(&transfer.before, tensor, ask, &selected))
        goto fail;
    if (!selected) return !ask;
    if (ask) return true;
    bool is_state = transfer.before.state != old_state;
    struct payload *p = is_state ? &transfer.state : &transfer.conv;
    float *saved = is_state ? transfer.before.state : transfer.before.conv;
    const size_t bytes = p->count * sizeof(float);
    if (!saved || p->applied || !p->expected || !p->replacement ||
        memcmp(saved, p->expected, bytes)) goto fail;
    /* The observer validated and read this exact device cache root. */
    struct ggml_tensor *root = tensor->view_src;
    ggml_backend_tensor_set(root, p->replacement, 0, bytes);
    ggml_backend_tensor_get(root, saved, 0, bytes);
    if (memcmp(saved, p->replacement, bytes)) goto fail;
    p->applied = true;
    return true;
fail:
    transfer.failed = true;
    if (trace) trace->failed = true;
    return false;
}

static float *read_values(const char *path, size_t count) {
    int fd = open(path, O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);
    if (fd < 0) return NULL;
    struct stat st;
    size_t bytes = count*sizeof(float);
    float *v = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size == (off_t)bytes ?
        malloc(bytes) : NULL;
    for (size_t at = 0; v && at < bytes;) {
        ssize_t n = read(fd, (char *)v + at, bytes - at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { free(v); v = NULL; break; }
        at += (size_t)n;
    }
    char extra;
    bool complete = v && read(fd, &extra, 1) == 0;
    if (close(fd) || !complete) { free(v); return NULL; }
    for (size_t i = 0; i < count; ++i) if (!isfinite(v[i])) { free(v); return NULL; }
    return v;
}

int __wrap_main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "--check-input")) return __real_main(argc, argv);
#ifdef LIE_QUAL_MATCH_CURRENT_INPUT
    if (argc != 11 || !lie_qual_row_transfer_load("residual-45", argv[9], argv[10])) return 2;
#else
    if (argc != 9) return 2;
#endif
    transfer.state.count = GDN46_STATE_VALUES;
    transfer.conv.count = GDN46_CONV_VALUES;
    transfer.state.expected = read_values(argv[5], transfer.state.count);
    transfer.conv.expected = read_values(argv[6], transfer.conv.count);
    transfer.state.replacement = read_values(argv[7], transfer.state.count);
    transfer.conv.replacement = read_values(argv[8], transfer.conv.count);
    transfer.enabled = transfer.state.expected && transfer.state.replacement &&
                       transfer.conv.expected && transfer.conv.replacement;
    char *base[] = {argv[0], argv[1], argv[2], argv[3], argv[4], NULL};
    int status = transfer.enabled ? __real_main(5, base) : 2;
    fprintf(stderr, "GDN state transfer position=%u state=%d conv=%d failed=%d original_exit=%d\n",
            PREVIOUS, transfer.state.applied, transfer.conv.applied, transfer.failed, status);
    free(transfer.state.expected); free(transfer.state.replacement); free(transfer.before.state);
    free(transfer.conv.expected); free(transfer.conv.replacement); free(transfer.before.conv);
#ifdef LIE_QUAL_MATCH_CURRENT_INPUT
    status = lie_qual_row_transfer_result(status);
#endif
    return status ? status : (transfer.state.applied && transfer.conv.applied && !transfer.failed ? 0 : 1);
}
