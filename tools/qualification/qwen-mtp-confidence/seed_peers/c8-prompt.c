/* SPDX-License-Identifier: MIT */
/* Private link only. Reuse the single-cohort probe's owner, PLE clocks and
 * post-join output. The mask can only turn off already admitted prompts. */
#define G01_PLE_IO
#define __wrap_main g01_observe_ple
#include "ple-intervals.c"
#undef __wrap_main
#include "lie/hip_qwen_attention.h"
#include "lie/qwen_attention_model.h"

typedef struct {
    unsigned decisions, admitted, triples;
    uint64_t first, last;
} route_sample;

static route_sample routes[8];
static const char *order;

bool __real_lie_qwen_attention_q4_c8_dense_prefill(const lie_qwen_attention_model_request *, bool);
bool __wrap_lie_qwen_attention_q4_c8_dense_prefill(const lie_qwen_attention_model_request *r,
                                                   bool q4) {
    if (!__real_lie_qwen_attention_q4_c8_dense_prefill(r, q4)) return false;
    if (!active || !order) abort();
    const size_t index = active - samples;
    route_sample *s = &routes[index];
    if (!s->decisions++) s->first = stamp();
    s->last = stamp();
    if (order[index] == '0') return false;
    ++s->admitted;
    return true;
}

bool __real_lie_hip_qwen_attention_head_triple(const lie_qwen_attention_plan *,
    const float *, const void *, const void *, const uint32_t *, uint32_t,
    float *, const uint32_t *, void *);
bool __wrap_lie_hip_qwen_attention_head_triple(const lie_qwen_attention_plan *plan,
    const float *q, const void *k, const void *v, const uint32_t *mask, uint32_t words,
    float *out, const uint32_t *pos, void *stream) {
    bool ok = __real_lie_hip_qwen_attention_head_triple(plan, q, k, v, mask, words, out, pos, stream);
    if (ok && active && !mask && !plan->noop && !plan->sparse && plan->heads_per_block == 3)
        ++routes[active - samples].triples;
    return ok;
}

int __wrap_main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--build-info")) return __real_main(argc, argv);
    order = getenv("G01_C8_ORDER");
    if (!order || (strcmp(order, "01100110") && strcmp(order, "10011001"))) return 2;
    int rc = g01_observe_ple(argc, argv);
    bool valid = count == 8;
    for (unsigned i = 0; i < count; ++i) {
        const route_sample *s = &routes[i];
        fprintf(stderr, "G01_C8 [%u,%c,%u,%u,%u,%" PRIu64 ",%" PRIu64 "]\n",
                i, order[i], s->decisions, s->admitted, s->triples, s->first, s->last);
        unsigned expected = order[i] == '1' ? 12 : 0;
        if (s->decisions != 12 || s->admitted != expected || s->triples != expected)
            valid = false;
    }
    return rc ? rc : valid ? 0 : 3;
}
