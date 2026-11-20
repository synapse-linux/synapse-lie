/* SPDX-License-Identifier: MIT */
/* Diagnostic executable only. Link with --wrap=main,--wrap=lie_qual_reference_trace_callback.
 * The original read-only callback records the row before replacement. */
#define _POSIX_C_SOURCE 200809L
#include "reference_activation_trace.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { WIDTH = 2560, FOCUS_POSITION = 5367 };
static struct {
    char name[GGML_MAX_NAME];
    float expected[WIDTH], replacement[WIDTH], readback[WIDTH];
    bool applied, failed;
} transfer;

bool __real_lie_qual_reference_trace_callback(struct ggml_tensor *, bool, void *);
int __real_main(int, char **);

static bool read_row(const char *path, float *row) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return false;
    const size_t size = WIDTH * sizeof(*row);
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
    for (size_t i = 0; valid && i < WIDTH; ++i) valid = isfinite(row[i]);
    return valid;
}

bool __wrap_lie_qual_reference_trace_callback(struct ggml_tensor *t, bool ask, void *data) {
    lie_qual_reference_trace *trace = data;
    bool selected = __real_lie_qual_reference_trace_callback(t, ask, data);
    if (!selected || ask || !trace->active || strcmp(t->name, transfer.name)) return selected;
    /* Both precision modes can materialize the projected row, either directly
     * from the projection or after applying its learned weight scale. */
    if (transfer.applied || transfer.failed || trace->failed || !trace->sink ||
        trace->sink->geometry.position != FOCUS_POSITION || trace->batch_rows != 1 ||
        !trace->row || trace->row_bytes < sizeof(transfer.expected) ||
        (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL) ||
        t->view_src || !t->buffer || !t->data ||
        (t->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_PARAM)) ||
        ggml_backend_buffer_is_host(t->buffer) ||
        ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
        t->type != GGML_TYPE_F32 || t->ne[0] != WIDTH || t->ne[1] != 1 ||
        t->ne[2] != 1 || t->ne[3] != 1 || t->nb[0] != sizeof(float) ||
        memcmp(trace->row, transfer.expected, sizeof(transfer.expected))) {
        transfer.failed = true;
        trace->failed = true;
        return false;
    }
    ggml_backend_tensor_set(t, transfer.replacement, 0, sizeof(transfer.replacement));
    ggml_backend_tensor_get(t, transfer.readback, 0, sizeof(transfer.readback));
    if (memcmp(transfer.readback, transfer.replacement, sizeof(transfer.readback))) {
        transfer.failed = true;
        trace->failed = true;
        return false;
    }
    transfer.applied = true;
    return true;
}

int __wrap_main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "--check-input")) return __real_main(argc, argv);
    if (argc != 8 || (strcmp(argv[5], "44") && strcmp(argv[5], "45") && strcmp(argv[5], "46")) ||
        !read_row(argv[6], transfer.expected) || !read_row(argv[7], transfer.replacement)) {
        fputs("Expected model, case, SHA256, output directory, block 44/45/46, reference row and replacement row.\n", stderr);
        return 2;
    }
    snprintf(transfer.name, sizeof(transfer.name), "linear_attn_out-%s", argv[5]);
    char *base[] = {argv[0], argv[1], argv[2], argv[3], argv[4], NULL};
    int status = __real_main(5, base);
    fprintf(stderr, "GDN row transfer %s applied=%d failed=%d original_exit=%d\n",
            transfer.name, transfer.applied, transfer.failed, status);
    return status ? status : (transfer.applied && !transfer.failed ? 0 : 1);
}
