/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_router.h"
#include "lie/gguf.h"
#include <stdio.h>

static lie_status invalid(lie_error *e, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return LIE_INVALID;
}
static int span_valid(lie_cuda_span s, uint64_t bytes, unsigned alignment) {
    uintptr_t p = (uintptr_t)s.data;
    return p && p % alignment == 0 && bytes <= s.bytes && bytes <= SIZE_MAX &&
           bytes <= UINTPTR_MAX - p;
}
static int overlaps(lie_cuda_span a, uint64_t an, lie_cuda_span b, uint64_t bn) {
    uintptr_t x = (uintptr_t)a.data, y = (uintptr_t)b.data;
    return an && bn && (x < y ? y - x < an : x - y < bn);
}
static int matrix_bytes(const lie_cuda_qwen4exp_tensor_view *v,
                        uint32_t k, uint32_t n, uint64_t *bytes,
                        unsigned *alignment) {
    if (!v || v->rank != 2 || v->dimensions[0] != k || v->dimensions[1] != n) return 0;
    switch (v->type) {
        case LIE_GGUF_Q8_0:
            if (k % 32u) return 0;
            *bytes = (uint64_t)n * (k / 32u) * 34u; *alignment = 2; return 1;
        case LIE_GGUF_BF16: *bytes = (uint64_t)n * k * 2u; *alignment = 2; return 1;
        case LIE_GGUF_F16: *bytes = (uint64_t)n * k * 2u; *alignment = 2; return 1;
        case LIE_GGUF_F32: *bytes = (uint64_t)n * k * 4u; *alignment = 4; return 1;
        default: return 0;
    }
}
static int vector_bytes(const lie_cuda_qwen4exp_tensor_view *v,
                        uint32_t k, uint64_t *bytes, unsigned *alignment) {
    if (!v || v->rank != 1 || v->dimensions[0] != k) return 0;
    switch (v->type) {
        case LIE_GGUF_Q8_0:
            if (k % 32u) return 0;
            *bytes = (uint64_t)(k / 32u) * 34u; *alignment = 2; return 1;
        case LIE_GGUF_BF16: case LIE_GGUF_F16:
            *bytes = (uint64_t)k * 2u; *alignment = 2; return 1;
        case LIE_GGUF_F32: *bytes = (uint64_t)k * 4u; *alignment = 4; return 1;
        default: return 0;
    }
}

lie_status lie_cuda_qwen4exp_router_plan(
    const lie_cuda_qwen4exp_router_args *a,
    lie_cuda_qwen4exp_router_sizes *out, lie_error *e) {
    if (!a || !out || a->abi_version != LIE_CUDA_QWEN4EXP_ROUTER_ABI ||
        a->struct_bytes != sizeof(*a) || a->mode>LIE_CUDA_QMM_PREFILL || !a->rows || a->rows > 65535u ||
        a->hidden != 2560u || !a->stream)
        return invalid(e, "Invalid Qwen4Exp router ABI or model geometry");
    uint64_t router_bytes, shared_bytes; unsigned router_align, shared_align;
    if (!matrix_bytes(&a->router, a->hidden, LIE_CUDA_QWEN4EXP_ROUTER_EXPERTS,
                      &router_bytes, &router_align) ||
        !vector_bytes(&a->shared_router, a->hidden, &shared_bytes, &shared_align))
        return invalid(e, "Qwen4Exp router source views differ from the 512+1 profile");
    const uint64_t rows = a->rows;
    *out = (lie_cuda_qwen4exp_router_sizes){
        .input_bytes = rows * a->hidden * 2u,
        .router_weight_bytes = router_bytes,
        .shared_router_weight_bytes = shared_bytes,
        .router_logits_bytes = rows * LIE_CUDA_QWEN4EXP_ROUTER_EXPERTS * 4u,
        .shared_logit_bytes = rows * 4u,
        .logits_bytes = rows * (LIE_CUDA_QWEN4EXP_ROUTER_EXPERTS + 1u) * 4u,
        .expert_id_bytes = rows * LIE_CUDA_QWEN4EXP_ROUTER_SLOTS * 4u,
        .weights_bytes = rows * LIE_CUDA_QWEN4EXP_ROUTER_SLOTS * 4u
    };
    (void)router_align; (void)shared_align;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_router_validate(
    const lie_cuda_qwen4exp_router_args *a,
    lie_cuda_qwen4exp_router_sizes *out, lie_error *e) {
    lie_cuda_qwen4exp_router_sizes s;
    lie_status st = lie_cuda_qwen4exp_router_plan(a, &s, e);
    if (st != LIE_OK) return st;
    uint64_t router_bytes, shared_bytes; unsigned router_align, shared_align;
    (void)matrix_bytes(&a->router, a->hidden, LIE_CUDA_QWEN4EXP_ROUTER_EXPERTS,
                       &router_bytes, &router_align);
    (void)vector_bytes(&a->shared_router, a->hidden, &shared_bytes, &shared_align);
    const lie_cuda_span spans[] = {a->x, a->router.encoded, a->shared_router.encoded,
        a->router_logits, a->shared_logit, a->logits, a->expert_ids, a->weights,
        a->q8_partials};
    const uint64_t sizes[] = {s.input_bytes, s.router_weight_bytes, s.shared_router_weight_bytes,
        s.router_logits_bytes, s.shared_logit_bytes, s.logits_bytes, s.expert_id_bytes,
        s.weights_bytes,a->q8_partials.bytes};
    const unsigned aligns[] = {2u, router_align, shared_align, 4u, 4u, 4u, 4u, 4u,4u};
    for (size_t i = 0; i < sizeof(spans) / sizeof(spans[0]); ++i) {
        if(i==8u&&!sizes[i]) {
            if(spans[i].data||spans[i].bytes)
                return invalid(e,"Empty Qwen4Exp router Q8 scratch must have no loan");
            continue;
        }
        if (!span_valid(spans[i], sizes[i], aligns[i]))
            return invalid(e, "Invalid Qwen4Exp router loan span or alignment");
        for (size_t j = 0; j < i; ++j)
            if (overlaps(spans[i], sizes[i], spans[j], sizes[j]))
                return invalid(e, "Qwen4Exp router buffer spans overlap");
    }
    *out = s;
    return LIE_OK;
}
