/* SPDX-License-Identifier: MIT */
#include "q2-native-tail16-binding.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
    unsigned refusals = 0;
    for (unsigned width = 16; width <= 48; width += 32) {
        lie_qwen_routed_request r = {LIE_QWEN_ROUTED_Q2_SCALED_HALF, 10, width, 37, 2560, 640, false};
        lie_qwen_routed_bindings b = {(void *)0x10000, NULL, (void *)0x20000,
            (float *)0x30000, NULL, (int32_t *)0x40000, (int32_t *)0x50000,
            (int32_t *)0x60000, (int32_t *)0x70000, NULL, (void *)0x80000};
        const void *v[] = {b.weights, b.input, b.tiles, b.bounds, b.rows_out,
            b.rows_out, NULL, b.output_half, NULL, b.inverse};
        const void *args[12];
        for (unsigned i = 0; i < 9; ++i) args[i] = v + i;
        args[9] = &r.m; args[10] = &r.k; args[11] = v + 9;
        uint32_t grid[] = {20, 37, 1}, block[] = {256, 1, 1};
        assert(lie_q2_tail16_graph_node(&r, &b, args, 12, grid, block, 0));
        for (unsigned i = 0; i < 12; ++i) {
            const void *saved = args[i]; args[i] = NULL;
            assert(!lie_q2_tail16_graph_node(&r, &b, args, 12, grid, block, 0)); ++refusals;
            const size_t wrong = i == 9 ? 2561 : i == 10 ? 641 : 0x90000;
            args[i] = &wrong;
            assert(!lie_q2_tail16_graph_node(&r, &b, args, 12, grid, block, 0)); ++refusals;
            args[i] = saved;
        }
        /* Both slots must use rows_out even when rows_in has a valid address. */
        const void *input_rows = b.rows_in; args[4] = &input_rows;
        assert(!lie_q2_tail16_graph_node(&r, &b, args, 12, grid, block, 0)); ++refusals;
        args[4] = v + 4;
        for (unsigned i = 0; i < 3; ++i) {
            ++grid[i]; assert(!lie_q2_tail16_graph_node(&r, &b, args, 12, grid, block, 0)); --grid[i]; ++refusals;
            ++block[i]; assert(!lie_q2_tail16_graph_node(&r, &b, args, 12, grid, block, 0)); --block[i]; ++refusals;
        }
        assert(!lie_q2_tail16_graph_node(&r, &b, args, 11, grid, block, 0)); ++refusals;
        assert(!lie_q2_tail16_graph_node(&r, &b, args, 12, grid, block, 16)); ++refusals;
        r.tile_rows = 64;
        assert(!lie_q2_tail16_graph_node(&r, &b, args, 12, grid, block, 0)); ++refusals;
    }
    for (unsigned mode = 0; mode < 2; ++mode) {
        unsigned owners[20480] = {0};
        for (uint32_t i = 0; i < 20480; ++i) {
            uint32_t slot = lie_q2_tail16_slot(i, 20480, mode);
            assert(slot < 20480 && owners[slot]++ == 0);
        }
        for (unsigned i = 0; i < 20480; ++i) assert(owners[i] == 1);
    }
    assert(lie_q2_tail16_slot(0, 0, 0) == UINT32_MAX);
    assert(lie_q2_tail16_slot(20480, 20480, 0) == UINT32_MAX);
    assert(lie_q2_tail16_slot(0, 20480, 2) == UINT32_MAX);
    assert(lie_q2_tail16_slot(0, 37, 1) == UINT32_MAX);
    printf("Q2 native16 full graph ABI: %u refusals, two slot bijections passed\n", refusals);
    return 0;
}
