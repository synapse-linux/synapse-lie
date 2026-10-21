/* SPDX-License-Identifier: MIT */
#include "lie/qwen_routed.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>
int main(void) {
    lie_qwen_routed_request r = {LIE_QWEN_ROUTED_Q2_SCALED_HALF, 10, 48, 512, 2560, 640, false};
    assert(lie_qwen_routed_pair_load_eligible(&r));
    assert(!lie_qwen_routed_pair_load_eligible(NULL));
    lie_qwen_routed_request q = r;
    q.m--; assert(!lie_qwen_routed_pair_load_eligible(&q));
    q=r; q.k=768; assert(!lie_qwen_routed_pair_load_eligible(&q));
    q=r; q.tile_rows=16; assert(!lie_qwen_routed_pair_load_eligible(&q));
    q=r; q.tile_rows=64; assert(!lie_qwen_routed_pair_load_eligible(&q));
    q=r; q.packed=true; assert(!lie_qwen_routed_pair_load_eligible(&q));
    q=r; q.tiles=0; assert(!lie_qwen_routed_pair_load_eligible(&q));
    q=r; q.storage_type=8; assert(!lie_qwen_routed_pair_load_eligible(&q));
    q=r; q.operation=LIE_QWEN_ROUTED_Q2_SCALED; assert(!lie_qwen_routed_pair_load_eligible(&q));
    puts("Q2 paired-code C17 gate passed; no GPU work");
    return 0;
}
