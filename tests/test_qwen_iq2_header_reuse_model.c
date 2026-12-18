/* SPDX-License-Identifier: MIT */
/* Borrowed-call recorder: CPU contracts only, not numerical GPU evidence. */
#include "lie/hip_qwen_iq2_header_reuse_model.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
static unsigned native_calls, candidate_calls, residency_calls;
static bool resident_ok = true, submit_ok = true;
static const lie_qwen_routed_request *seen_request;
static const lie_qwen_routed_bindings *seen_binding;
static void *seen_stream;
bool lie_hip_qwen_iq2_header_reuse_resident(void) {
    ++residency_calls;
    return resident_ok;
}
static bool record(const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b, void *stream) {
    seen_request = r; seen_binding = b; seen_stream = stream;
    return submit_ok;
}
bool lie_hip_qwen_iq2_feature_wide128(const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b, void *stream) {
    ++native_calls;
    return record(r, b, stream);
}
bool lie_qualify_iq2_feature_header_reuse(const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b, void *stream) {
    ++candidate_calls;
    return record(r, b, stream);
}
static void clear(void) { native_calls = candidate_calls = residency_calls = 0; }
int main(void) {
    const lie_qwen_iq2_commit_request r = {
        {LIE_QWEN_ROUTED_IQ2_PAIR, 16, 128, 1536, 640, 2560, false},
        2048, 512, 10, true, true, true};
    const lie_qwen_iq2_prefill_scope scope = {0, 2048, 262273, true, false};
    void *p = (void*)(uintptr_t)0x1000, *stream = (void*)(uintptr_t)0x2000;
    const lie_qwen_routed_bindings b = {
        .weights=p, .up=p, .input=p, .tiles=p, .bounds=p,
        .rows_in=p, .rows_out=p, .output=p};
    for (unsigned enabled = 0; enabled < 2; ++enabled) {
        for (uint32_t prefix = 0; prefix < 8192; prefix += 2048) {
            lie_qwen_iq2_prefill_scope s = scope; s.prefix_tokens = prefix;
            clear();
            assert(lie_qwen_iq2_header_reuse_model_submit(&r, &s, &b, enabled, stream));
            assert(residency_calls == 1 && native_calls == !enabled && candidate_calls == enabled);
            assert(seen_request == &r.routed && seen_binding == &b && seen_stream == stream);
        }
        clear(); submit_ok = false;
        assert(!lie_qwen_iq2_header_reuse_model_submit(&r, &scope, &b, enabled, stream));
        assert(residency_calls == 1 && native_calls == !enabled && candidate_calls == enabled);
        submit_ok = true; resident_ok = false;
        assert(!lie_qwen_iq2_header_reuse_model_submit(&r, &scope, &b, enabled, stream));
        assert(residency_calls == 2 && native_calls == !enabled && candidate_calls == enabled);
        resident_ok = true;
    }
    unsigned fallback_cases = 0;
    for (unsigned bad = 0; bad < 25; ++bad) {
        lie_qwen_iq2_commit_request v = r;
        lie_qwen_iq2_prefill_scope s = scope;
        switch (bad) {
        case 0: v.enabled=false; break; case 1: v.qualified_target=false; break;
        case 2: v.ordinary_prefill=false; break; case 3: v.tokens=1; break;
        case 4: v.tokens=2047; break; case 5: v.tokens=4096; break;
        case 6: v.experts=256; break; case 7: v.used=8; break;
        case 8: v.routed.storage_type=8; break; case 9: v.routed.tile_rows=64; break;
        case 10: v.routed.m=641; break; case 11: v.routed.k=2048; break;
        case 12: v.routed.packed=true; break; case 13: v.routed.tiles=0; break;
        case 14: v.routed.operation=LIE_QWEN_ROUTED_Q2; break;
        case 15: s.ordinary_prefill=false; break; case 16: s.chunk_tokens=1; break;
        case 17: s.chunk_tokens=2047; break; case 18: s.chunk_tokens=4096; break;
        case 19: s.prefix_tokens=8192; break; case 20: s.prefix_tokens=UINT32_MAX; break;
        case 21: s.context_capacity=2047; break; case 22: s.context_capacity=0; break;
        case 23: s.prefix_tokens=262144; break; default: s.chunk_tokens=0;
        }
        for (unsigned enabled = 0; enabled < 2; ++enabled) {
            clear();
            assert(lie_qwen_iq2_header_reuse_model_submit(&v, &s, &b, enabled, stream));
            assert(native_calls == 1 && !candidate_calls && !residency_calls);
            assert(seen_request == &v.routed && seen_binding == &b && seen_stream == stream);
            ++fallback_cases;
        }
    }
    for (unsigned enabled = 0; enabled < 2; ++enabled) {
        clear();
        assert(lie_qwen_iq2_header_reuse_model_submit(&r, NULL, &b, enabled, stream));
        assert(native_calls == 1 && !candidate_calls && !residency_calls);
        for (unsigned bad = 0; bad < 8; ++bad) {
            lie_qwen_routed_bindings missing = b;
            switch (bad) {
            case 0: missing.weights=NULL; break; case 1: missing.up=NULL; break;
            case 2: missing.input=NULL; break; case 3: missing.tiles=NULL; break;
            case 4: missing.bounds=NULL; break; case 5: missing.rows_in=NULL; break;
            case 6: missing.rows_out=NULL; break; default: missing.output=NULL;
            }
            clear();
            assert(!lie_qwen_iq2_header_reuse_model_submit(&r, &scope, &missing, enabled, stream));
            assert(!native_calls && !candidate_calls && !residency_calls);
        }
        clear();
        assert(!lie_qwen_iq2_header_reuse_model_submit(NULL, &scope, &b, enabled, stream));
        assert(!lie_qwen_iq2_header_reuse_model_submit(&r, &scope, NULL, enabled, stream));
        assert(!native_calls && !candidate_calls && !residency_calls);
    }
    assert(fallback_cases == 50);
    puts("C17 owner PASS: 8 qualified arms, 52 native fallback cases, 20 null/binding refusals; equal residency, exact borrowed pointers, no retry; CPU only");
    return 0;
}
