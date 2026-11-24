/* SPDX-License-Identifier: MIT */
#include "iq2-commit-probe.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>
int main(void) {
    unsigned storage = 0;
    lie_qwen_routed_request r = {LIE_QWEN_ROUTED_IQ2_PAIR, 16, 128, 512, 640, 2560, false};
    lie_qwen_routed_bindings b = {&storage, &storage, &storage, NULL, NULL,
        (int32_t *)&storage, (int32_t *)&storage, (int32_t *)&storage,
        (int32_t *)&storage, &storage, NULL};
    assert(lie_iq2_commit_bindings_valid(&r, &b));
    assert(!lie_iq2_commit_bindings_valid(NULL, &b));
    assert(!lie_iq2_commit_bindings_valid(&r, NULL));
    lie_qwen_routed_request q = r;
    q.m--; assert(!lie_iq2_commit_bindings_valid(&q, &b));
    q=r; q.k=2304; assert(!lie_iq2_commit_bindings_valid(&q, &b));
    q=r; q.tile_rows=64; assert(!lie_iq2_commit_bindings_valid(&q, &b));
    q=r; q.packed=true; assert(!lie_iq2_commit_bindings_valid(&q, &b));
    q=r; q.tiles=0; assert(!lie_iq2_commit_bindings_valid(&q, &b));
    q=r; q.storage_type=10; assert(!lie_iq2_commit_bindings_valid(&q, &b));
    q=r; q.operation=LIE_QWEN_ROUTED_F16_PAIR;
    assert(!lie_iq2_commit_bindings_valid(&q, &b));
    lie_qwen_routed_bindings missing = b;
    missing.up=NULL; assert(!lie_iq2_commit_bindings_valid(&r, &missing));
    missing=b; missing.weights=NULL; assert(!lie_iq2_commit_bindings_valid(&r, &missing));
    missing=b; missing.input=NULL; assert(!lie_iq2_commit_bindings_valid(&r, &missing));
    missing=b; missing.output=NULL; assert(!lie_iq2_commit_bindings_valid(&r, &missing));
    puts("IQ2 direct-commit C17 binding passed; no GPU work");
    return 0;
}
