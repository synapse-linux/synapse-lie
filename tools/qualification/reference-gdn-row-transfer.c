/* SPDX-License-Identifier: MIT */
/* Diagnostic executable only. Link with --wrap=main,--wrap=lie_qual_reference_trace_callback.
 * The original read-only callback records the row before replacement. */
#define _POSIX_C_SOURCE 200809L
#include "reference_row_transfer.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { WIDTH = 2560, STREAMS = 4, FOCUS_POSITION = 5367 };
enum row_kind { PROJECTED_ATTENTION, POST_FFN_RESIDUAL };
static struct {
    char name[GGML_MAX_NAME];
    enum row_kind kind;
    float expected[WIDTH * STREAMS], replacement[WIDTH * STREAMS], readback[WIDTH * STREAMS];
    bool applied, failed;
} transfer;

bool __real_lie_qual_reference_trace_callback(struct ggml_tensor *, bool, void *);
int __real_main(int, char **);

static size_t row_values(void) {
    return transfer.kind == POST_FFN_RESIDUAL ? WIDTH * STREAMS : WIDTH;
}

static bool read_row(const char *path, float *row) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return false;
    const size_t count = row_values();
    const size_t size = count * sizeof(*row);
    struct stat st;
    bool valid = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size == (off_t)size;
    size_t done = 0;
    while (valid && done < size) {
        ssize_t n = read(fd, (char *)row + done, size - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) valid = false;
        else done += (size_t)n;
    }
    char extra;
    if (valid && read(fd, &extra, 1) != 0) valid = false;
    if (close(fd)) valid = false;
    for (size_t i = 0; valid && i < count; ++i) valid = isfinite(row[i]);
    return valid;
}

static bool expected_operation(const struct ggml_tensor *t) {
    if (transfer.kind == POST_FFN_RESIDUAL)
        return (t->op == GGML_OP_DSV4_HC_POST || t->op == GGML_OP_ADD) &&
               t->ne[1] == STREAMS && t->nb[1] == WIDTH * sizeof(float);
    return (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL) && t->ne[1] == 1;
}

bool lie_qual_row_transfer_observe(struct ggml_tensor *t, bool ask, void *data) {
    lie_qual_reference_trace *trace = data;
    bool selected = __real_lie_qual_reference_trace_callback(t, ask, data);
    if (!selected || ask || !trace->active || strcmp(t->name, transfer.name)) return selected;
    const size_t bytes = row_values() * sizeof(float);
    if (transfer.applied || transfer.failed || trace->failed || !trace->sink ||
        trace->sink->geometry.position != FOCUS_POSITION || trace->batch_rows != 1 ||
        !trace->row || trace->row_bytes < bytes || !expected_operation(t) ||
        t->view_src || !t->buffer || !t->data ||
        (t->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_PARAM)) ||
        ggml_backend_buffer_is_host(t->buffer) ||
        ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
        t->type != GGML_TYPE_F32 || t->ne[0] != WIDTH ||
        t->ne[2] != 1 || t->ne[3] != 1 || t->nb[0] != sizeof(float) ||
        memcmp(trace->row, transfer.expected, bytes)) {
        transfer.failed = true;
        trace->failed = true;
        return false;
    }
    ggml_backend_tensor_set(t, transfer.replacement, 0, bytes);
    ggml_backend_tensor_get(t, transfer.readback, 0, bytes);
    if (memcmp(transfer.readback, transfer.replacement, bytes)) {
        transfer.failed = true;
        trace->failed = true;
        return false;
    }
    transfer.applied = true;
    return true;
}

bool lie_qual_row_transfer_load(const char *block, const char *expected, const char *donor) {
    transfer.kind = PROJECTED_ATTENTION;
    transfer.applied = false;
    transfer.failed = false;
    if (strncmp(block, "residual-", 9) == 0) {
        transfer.kind = POST_FFN_RESIDUAL;
        block += 9;
    }
    if ((strcmp(block, "44") && strcmp(block, "45") && strcmp(block, "46")) ||
        !read_row(expected, transfer.expected) || !read_row(donor, transfer.replacement)) {
        fputs("Expected block 44/45/46, optionally prefixed with residual-, and two matching row files.\n", stderr);
        return false;
    }
    snprintf(transfer.name, sizeof(transfer.name), "%s-%s",
             transfer.kind == POST_FFN_RESIDUAL ? "l_last" : "linear_attn_out", block);
    return true;
}

int lie_qual_row_transfer_result(int status) {
    fprintf(stderr, "GDN row transfer %s applied=%d failed=%d original_exit=%d\n",
            transfer.name, transfer.applied, transfer.failed, status);
    return status ? status : (transfer.applied && !transfer.failed ? 0 : 1);
}

#ifndef LIE_QUAL_ROW_TRANSFER_COMPONENT
bool __wrap_lie_qual_reference_trace_callback(struct ggml_tensor *t, bool ask, void *data) {
    return lie_qual_row_transfer_observe(t, ask, data);
}

int __wrap_main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "--check-input")) return __real_main(argc, argv);
    if (argc != 8 || !lie_qual_row_transfer_load(argv[5], argv[6], argv[7])) return 2;
    char *base[] = {argv[0], argv[1], argv[2], argv[3], argv[4], NULL};
    return lie_qual_row_transfer_result(__real_main(5, base));
}
#endif
