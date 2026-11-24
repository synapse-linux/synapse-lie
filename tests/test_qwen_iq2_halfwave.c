/* SPDX-License-Identifier: MIT */
#include "lie/qwen_routed.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>
int main(void) {
    lie_qwen_routed_request r = {LIE_QWEN_ROUTED_IQ2_PAIR, 16, 128, 512, 640, 2560, false};
    assert(lie_qwen_routed_iq2_halfwave_eligible(&r));
    assert(!lie_qwen_routed_iq2_halfwave_eligible(NULL));
    lie_qwen_routed_request q = r;
    q.m--; assert(!lie_qwen_routed_iq2_halfwave_eligible(&q));
    q=r; q.k--; assert(!lie_qwen_routed_iq2_halfwave_eligible(&q));
    q=r; q.tile_rows=64; assert(!lie_qwen_routed_iq2_halfwave_eligible(&q));
    q=r; q.packed=true; assert(!lie_qwen_routed_iq2_halfwave_eligible(&q));
    q=r; q.tiles=0; assert(!lie_qwen_routed_iq2_halfwave_eligible(&q));
    q=r; q.storage_type=10; assert(!lie_qwen_routed_iq2_halfwave_eligible(&q));
    q=r; q.operation=LIE_QWEN_ROUTED_F16_PAIR;
    assert(!lie_qwen_routed_iq2_halfwave_eligible(&q));
    puts("IQ2 half-wave C17 diagnostic gate passed; no GPU work");
    return 0;
}
