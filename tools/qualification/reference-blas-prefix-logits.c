/* SPDX-License-Identifier: MIT */
/* Observe the first forward's BLAS call. Record whether the selected
 * diagnostic installs its final-head or decoder-layer callback. */
#define _POSIX_C_SOURCE 200809L
#include "llama.h"
#include "reference_blas_forward.h"
#if defined(LIE_QUAL_LAYER0_TRACE) || defined(LIE_QUAL_REFERENCE_HC_PRECISION) || (defined(LIE_QUAL_ACTIVATION_TRACE) && !defined(LIE_QUAL_ACTIVATION_DECODE_TAIL))
#error "Unsupported graph callback for the BLAS diagnostic"
#endif
static lie_qual_reference_blas_forward blas_forward;
static bool graph_callback_absent;
static bool expected_callback;
static int32_t observed_decode(struct llama_context *, struct llama_batch);
static struct llama_context *observed_context(struct llama_model *, struct llama_context_params);
#define llama_decode observed_decode
#define llama_init_from_model observed_context
#define main original_reference_main
#include "reference-prefix-logits.c"
#undef main
#undef llama_init_from_model
#undef llama_decode

struct forward_args {
    struct llama_context *context;
    struct llama_batch batch;
};
static int32_t original_forward(void *opaque) {
    struct forward_args *args = opaque;
    return llama_decode(args->context, args->batch);
}
static int32_t observed_decode(struct llama_context *context, struct llama_batch batch) {
    struct forward_args args = {context, batch};
    const bool first = batch.n_tokens == CHUNK && batch.pos && batch.pos[0] == 0;
    return lie_qual_reference_blas_forward_once(&blas_forward, first, original_forward, &args);
}
static struct llama_context *observed_context(struct llama_model *model, struct llama_context_params params) {
    graph_callback_absent = params.cb_eval == NULL && params.cb_eval_user_data == NULL;
#ifdef LIE_QUAL_REFERENCE_HEAD_TRACE
    expected_callback = params.cb_eval == lie_qual_reference_head_callback && params.cb_eval_user_data != NULL;
#elif defined(LIE_QUAL_ACTIVATION_DECODE_TAIL)
    expected_callback = params.cb_eval == lie_qual_reference_trace_callback && params.cb_eval_user_data != NULL;
#else
    expected_callback = graph_callback_absent;
#endif
    if (!expected_callback) { blas_forward.failed = true; return NULL; }
    return llama_init_from_model(model, params);
}

static bool write_blas_receipt(const char *directory, int original_exit) {
    const int dir = open(directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (dir < 0) return false;
    const int fd = openat(dir, "blas-call.json", O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    close(dir);
    if (fd < 0) return false;
    json_object *report = json_object_new_object(), *api = json_object_new_object();
    if (!report || !api) { if (report) json_object_put(report); if (api) json_object_put(api); close(fd); return false; }
    json_object_object_add(report, "complete", json_object_new_boolean(blas_forward.complete && !blas_forward.failed));
    json_object_object_add(report, "graph_callback_absent", json_object_new_boolean(graph_callback_absent));
    json_object_object_add(report, "forward_calls", json_object_new_uint64(blas_forward.calls));
    json_object_object_add(report, "original_client_exit", json_object_new_int(original_exit));
    json_object_object_add(report, "first_forward_exit", json_object_new_int(blas_forward.first_forward_exit));
#define BLAS_FIELD(name) json_object_object_add(api, #name, json_object_new_int(blas_forward.note.name))
    BLAS_FIELD(source); BLAS_FIELD(status); BLAS_FIELD(trans_a); BLAS_FIELD(trans_b);
    BLAS_FIELD(m); BLAS_FIELD(n); BLAS_FIELD(k); BLAS_FIELD(a_type); BLAS_FIELD(b_type); BLAS_FIELD(c_type);
    BLAS_FIELD(lda); BLAS_FIELD(ldb); BLAS_FIELD(ldc); BLAS_FIELD(compute_type); BLAS_FIELD(algorithm);
#undef BLAS_FIELD
    json_object_object_add(report, "actual_BLAS_call", api);
    const char *text = json_object_to_json_string_ext(report, JSON_C_TO_STRING_PLAIN);
    size_t bytes = text ? strlen(text) : 0, at = 0;
    bool ok = bytes && bytes <= 4096;
    while (ok && at < bytes) {
        ssize_t n = write(fd, text + at, bytes - at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { ok = false; break; }
        at += (size_t)n;
    }
    if (close(fd)) ok = false;
    json_object_put(report);
    return ok;
}
int main(int argc, char **argv) {
    const int original = original_reference_main(argc, argv);
    /* A pre-forward refusal owns no observation output directory. Preserve
     * that refusal without creating a receipt in a caller-supplied directory. */
    if (original != 0 || argc != 5 || !strcmp(argv[1], "--check-input")) return original;
    if (!write_blas_receipt(argv[4], original)) return original ? original : 1;
    return blas_forward.complete && !blas_forward.failed && expected_callback ? 0 : 1;
}
