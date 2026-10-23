/* SPDX-License-Identifier: MIT */
/* C17 synthetic protocol owner. Mock callbacks perform no model inference. */
#include "prefill-boundary-probe.h"
#include "prefill-scope-gpu.h"
#include "lie/qwen_preparation.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int identity;
static int32_t ids[2048];
static const lie_qwen_preparation_sequence binding = {3, 5, 7, 11};
lie_status __wrap_lie_qwen_preparation_submit(lie_qwen_preparation *,
    const lie_qwen_preparation_sequence *, uint32_t, const int32_t *, size_t,
    const int32_t *, size_t, uint64_t *, lie_error *);
lie_status __wrap_lie_sequence_prefill(lie_sequence *, const int32_t *, size_t, lie_error *);
lie_status __real_lie_qwen_preparation_submit(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint32_t begin, const int32_t *history,
    size_t history_count, const int32_t *tokens, size_t rows, uint64_t *ticket,
    lie_error *error) {
    (void)begin; (void)error;
    if (p != (lie_qwen_preparation *)&identity || s != &binding ||
        history || history_count || tokens != ids || rows != 2048 || !ticket)
        return LIE_INVALID;
    *ticket = 19;
    return LIE_OK;
}
lie_status __real_lie_sequence_prefill(lie_sequence *s, const int32_t *tokens,
                                      size_t count, lie_error *error) {
    (void)error;
    if (s != (lie_sequence *)&identity || tokens != ids || count > UINT32_MAX)
        return LIE_INVALID;
    return lie_diag_scope_gpu_step((uint32_t)count, true) ? LIE_BACKEND_FAILED : LIE_OK;
}
static int fixture(int argc, char **argv) {
    (void)argc; (void)argv;
    int result = lie_diag_scope_gpu_open();
    const uint32_t contexts[] = {2048, 4096, 65536, 262144};
    for (unsigned i = 0; !result && i < sizeof(contexts)/sizeof(*contexts); ++i) {
        uint64_t ticket = 0; lie_error error = {0};
        lie_status rc = __wrap_lie_qwen_preparation_submit((lie_qwen_preparation *)&identity,
            &binding, contexts[i] - 2048, NULL, 0, ids, 2048, &ticket, &error);
        if (rc != LIE_OK || ticket != 19 ||
            __wrap_lie_sequence_prefill((lie_sequence *)&identity, ids, contexts[i], &error) != LIE_OK)
            result = 1;
        if (!result) result = lie_diag_scope_gpu_step(contexts[i], false);
    }
    result |= lie_diag_scope_gpu_close();
    if (!result) puts("{\"event\":\"scope_fixture\",\"arrays\":8,\"elements_each\":257,\"model_inference\":false,\"performance_assessed\":false,\"passed\":true}");
    return result;
}
int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--build-info")) {
        puts("C17/HIP synthetic prefill marker protocol; gfx1151; no model; no performance evidence");
        return 0;
    }
    const char *path = getenv("LIE_DIAG_PREFILL_BOUNDARIES");
    if (!path || !*path) {
        fputs("Synthetic scope fixture requires an absolute observer output path\n", stderr);
        return 1;
    }
    return lie_diag_prefill_run(argc, argv, fixture);
}
