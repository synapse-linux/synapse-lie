/* SPDX-License-Identifier: MIT */
#include "deepseek41_ffn_internal.h"

bool lie_hip_deepseek41_ffn_prepare(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_router_request *r, const lie_deepseek41_ffn_buffers *b, void *stream) {
    lie_deepseek41_ffn_binding p;
    return lie_deepseek41_ffn_bind(catalog, r, b, &p) &&
           lie_hip_deepseek41_hc_prepare(&p.prepare, &b->hc, stream) &&
           lie_hip_deepseek41_router(catalog, r, &p.router, stream);
}

bool lie_hip_deepseek41_ffn_shared(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_router_request *r, const lie_deepseek41_ffn_buffers *b, void *stream) {
    lie_deepseek41_ffn_binding p;
    if (!lie_deepseek41_ffn_bind(catalog, r, b, &p))
        return false;
    const lie_deepseek41_dense_buffers gate = {p.router.normalized, b->shared_gate, b->shared_gate_result};
    const lie_deepseek41_dense_buffers up = {p.router.normalized, b->shared_up, b->shared_up_result};
    const lie_deepseek41_dense_buffers down = {b->shared_middle, b->shared_down, b->shared_output};
    return lie_hip_deepseek41_dense(&p.shared_pair, &gate, stream) &&
           lie_hip_deepseek41_dense(&p.shared_pair, &up, stream) &&
           lie_hip_deepseek41_ffn_swiglu(p.shared_activation, r->rows, b, stream) &&
           lie_hip_deepseek41_dense(&p.shared_down, &down, stream);
}

bool lie_hip_deepseek41_ffn_routed(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_router_request *r, const lie_deepseek41_ffn_buffers *b, void *stream) {
    lie_deepseek41_ffn_binding p;
    return lie_deepseek41_ffn_bind(catalog, r, b, &p) &&
           (!b->routed_capacity || b->routed_capacity == r->rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN) &&
           lie_hip_deepseek41_routed(r->rows, &p.routed, stream);
}

bool lie_hip_deepseek41_ffn_routed_window(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_router_request *r, const lie_deepseek41_ffn_buffers *b,
    uint32_t first, uint32_t count, void *stream) {
    lie_deepseek41_ffn_binding p;
    return lie_deepseek41_ffn_bind(catalog, r, b, &p) && b->routed_capacity && count <= b->routed_capacity &&
           lie_hip_deepseek41_routed_window(r->rows, first, count, &p.routed, stream);
}

bool lie_hip_deepseek41_ffn_expand(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_router_request *r, const lie_deepseek41_ffn_buffers *b, void *stream) {
    lie_deepseek41_ffn_binding p;
    return lie_deepseek41_ffn_bind(catalog, r, b, &p) &&
           lie_hip_deepseek41_hc_expand(&p.expand, &p.expansion, stream);
}
