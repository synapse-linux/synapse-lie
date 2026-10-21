/* SPDX-License-Identifier: MIT */
#include "lie/qwen_routed.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>
static bool eligible(const lie_qwen_routed_request *r) {
    bool shared = lie_qwen_routed_q2_down_diagnostic_eligible(r);
    assert(shared == lie_qwen_routed_pair_load_eligible(r));
    if (!shared) assert(!lie_qwen_routed_live_act_eligible(r, 2048, true));
    return shared;
}
int main(void) {
    lie_qwen_routed_request r = {LIE_QWEN_ROUTED_Q2_SCALED_HALF, 10, 48, 512, 2560, 640, false};
    assert(eligible(&r));
    assert(lie_qwen_routed_live_act_eligible(&r, 2048, true));
    assert(!lie_qwen_routed_live_act_eligible(&r, 2048, false));
    for (uint32_t rows = 0; rows <= 4096; ++rows) {
        assert(lie_qwen_routed_live_act_eligible(&r, rows, true) == (rows == 2048));
        assert(!lie_qwen_routed_live_act_eligible(&r, rows, false));
    }
    assert(!lie_qwen_routed_live_act_eligible(NULL, 2048, true));
    assert(!eligible(NULL));
    lie_qwen_routed_request q = r;
    q.m--; assert(!eligible(&q));
    q=r; q.k=768; assert(!eligible(&q));
    q=r; q.tile_rows=16; assert(!eligible(&q));
    q=r; q.tile_rows=64; assert(!eligible(&q));
    q=r; q.packed=true; assert(!eligible(&q));
    q=r; q.tiles=0; assert(!eligible(&q));
    q=r; q.storage_type=8; assert(!eligible(&q));
    q=r; q.operation=LIE_QWEN_ROUTED_Q2_SCALED; assert(!eligible(&q));
    puts("Q2 down C17 gate and pair compatibility passed; no GPU work");
    return 0;
}
