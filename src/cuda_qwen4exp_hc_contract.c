/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_hc.h"
#include <limits.h>
#include <stdio.h>

enum { HIDDEN = 2560u, STREAMS = 4u, ROUTES = 11u, ROUTED = 10u,
       ROUTER_LOGITS = 513u, PSS_CHUNKS = HIDDEN / 256u };

static lie_status invalid(lie_error *e, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return LIE_INVALID;
}
static int multiply(uint64_t a, uint64_t b, uint64_t *out) {
    if (a && b > UINT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}
static int span_valid(lie_cuda_span span, uint64_t bytes, unsigned alignment) {
    uintptr_t p = (uintptr_t)span.data;
    return p && p % alignment == 0 && bytes <= span.bytes && bytes <= SIZE_MAX &&
           bytes <= UINTPTR_MAX - p;
}
static int overlap(lie_cuda_span a, uint64_t an, lie_cuda_span b, uint64_t bn) {
    uintptr_t x = (uintptr_t)a.data, y = (uintptr_t)b.data;
    return an && bn && (x < y ? y - x < an : x - y < bn);
}

lie_status lie_cuda_qwen4exp_hc_grouped_layout(
    const lie_cuda_qwen4exp_hc_grouped_args *a,
    lie_cuda_qwen4exp_hc_grouped_sizes *out, lie_error *e) {
    if (!a || !out || a->abi_version != LIE_CUDA_QWEN4EXP_HC_GROUPED_ABI ||
        a->struct_bytes != sizeof(*a) || !a->rows || a->rows > 65535u / ROUTES ||
        !a->stream || a->expert_output_f32>1u ||
        (a->mode!=LIE_CUDA_QMM_DECODE&&a->mode!=LIE_CUDA_QMM_PREFILL))
        return invalid(e, "Invalid Qwen4Exp grouped HC ABI, row count or stream");

    uint64_t rows = a->rows, h_elements, route_elements, pss_elements;
    if (!multiply(rows, STREAMS, &h_elements) ||
        !multiply(h_elements, HIDDEN, &h_elements) ||
        !multiply(rows, ROUTES, &route_elements) ||
        !multiply(rows, PSS_CHUNKS, &pss_elements) ||
        !multiply(pss_elements, STREAMS, &pss_elements) ||
        h_elements > UINT64_MAX / 2u || route_elements > UINT64_MAX / 4u ||
        pss_elements > UINT64_MAX / 4u ||
        route_elements > UINT64_MAX / HIDDEN / 4u ||
        rows > UINT64_MAX / ROUTER_LOGITS / 4u)
        return invalid(e, "Qwen4Exp grouped HC extent overflows");

    *out = (lie_cuda_qwen4exp_hc_grouped_sizes){
        .h = h_elements * 2u,
        .pss = pss_elements * 4u,
        .inject = rows * STREAMS * 2u,
        .expert_outputs = route_elements * HIDDEN * (a->expert_output_f32?4u:2u),
        .route_weights = route_elements * 4u,
        .logits = rows * ROUTER_LOGITS * 4u,
        .fault = 4u
    };
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_hc_grouped_validate(
    const lie_cuda_qwen4exp_hc_grouped_args *a,
    lie_cuda_qwen4exp_hc_grouped_sizes *out, lie_error *e) {
    lie_cuda_qwen4exp_hc_grouped_sizes s;
    lie_status st = lie_cuda_qwen4exp_hc_grouped_layout(a, &s, e);
    if (st != LIE_OK) return st;
    const lie_cuda_span spans[] = {a->h, a->hout, a->pss, a->inject,
        a->expert_outputs, a->route_weights, a->logits, a->fault};
    const uint64_t bytes[] = {s.h, s.h, s.pss, s.inject, s.expert_outputs,
        s.route_weights, s.logits, s.fault};
    const unsigned alignment[] = {16u, 16u, 4u, 2u, a->expert_output_f32?4u:2u, 4u, 4u, 4u};
    const char *const names[] = {"h", "hout", "pss", "inject",
        "expert_outputs", "route_weights", "logits", "fault"};
    for (size_t i = 0; i < sizeof(spans) / sizeof(spans[0]); ++i) {
        if (!span_valid(spans[i], bytes[i], alignment[i])) {
            if (e) snprintf(e->message, sizeof(e->message),
                "Invalid Qwen4Exp grouped HC span '%s': pointer=%p capacity=%llu required=%llu alignment=%u",
                names[i], spans[i].data,
                (unsigned long long)spans[i].bytes,
                (unsigned long long)bytes[i], alignment[i]);
            return LIE_INVALID;
        }
        for (size_t j = 0; j < i; ++j) {
            if (i == 1 && j == 0 && spans[i].data == spans[j].data) continue;
            if (overlap(spans[i], bytes[i], spans[j], bytes[j]))
                return invalid(e, "Qwen4Exp grouped HC spans overlap");
        }
    }
    *out = s;
    return LIE_OK;
}
