/* SPDX-License-Identifier: MIT */
#include "q2-tile32-graph.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    unsigned refusals = 0;
    for (unsigned arm = 0; arm < 2; ++arm) {
        lie_qwen_routed_request r = {LIE_QWEN_ROUTED_Q2_SCALED_HALF, 10,
            arm ? 32 : 48, 37, 2560, 640, false};
        lie_qwen_routed_bindings b = {(void *)0x10000, NULL, (void *)0x20000,
            (float *)0x30000, NULL, (int32_t *)0x40000, (int32_t *)0x50000,
            (int32_t *)0x60000, (int32_t *)0x60000, NULL, (void *)0x70000};
        uintptr_t values[12] = {(uintptr_t)b.weights, (uintptr_t)b.input,
            (uintptr_t)b.tiles, (uintptr_t)b.bounds, (uintptr_t)b.rows_out,
            (uintptr_t)b.rows_out, 0, (uintptr_t)b.output_half, 0, r.m, r.k,
            (uintptr_t)b.inverse};
        const void *args[12];
        for (unsigned i = 0; i < 12; ++i) args[i] = values + i;
        uint32_t grid[] = {20, 37, 1}, block[] = {256, 1, 1};
        assert(lie_q2_tile32_graph_matrix(arm != 0, &r, &b, args, 12, grid, block, 0));
        for (unsigned i = 0; i < 12; ++i) {
            ++values[i];
            assert(!lie_q2_tile32_graph_matrix(arm != 0, &r, &b, args, 12, grid, block, 0));
            --values[i]; ++refusals;
            args[i] = NULL;
            assert(!lie_q2_tile32_graph_matrix(arm != 0, &r, &b, args, 12, grid, block, 0));
            args[i] = values + i; ++refusals;
        }
        for (unsigned i = 0; i < 3; ++i) {
            ++grid[i];
            assert(!lie_q2_tile32_graph_matrix(arm != 0, &r, &b, args, 12, grid, block, 0));
            --grid[i]; ++refusals; ++block[i];
            assert(!lie_q2_tile32_graph_matrix(arm != 0, &r, &b, args, 12, grid, block, 0));
            --block[i]; ++refusals;
        }
        assert(!lie_q2_tile32_graph_matrix(arm != 0, &r, &b, args, 11, grid, block, 0)); ++refusals;
        assert(!lie_q2_tile32_graph_matrix(arm != 0, &r, &b, args, 12, grid, block, 16)); ++refusals;
    }
    const int32_t *bounds = (int32_t *)0x10000;
    int32_t *tiles = (int32_t *)0x20000;
    uint32_t *count = (uint32_t *)0x30000, expected = 37;
    uintptr_t values[] = {(uintptr_t)bounds, (uintptr_t)tiles, (uintptr_t)count};
    const void *args[] = {values, values + 1, values + 2, &expected};
    uint32_t grid[] = {1, 1, 1}, block[] = {32, 1, 1};
    assert(lie_q2_tile32_graph_map(bounds, tiles, count, 37, args, 4, grid, block, 0));
    for (unsigned i = 0; i < 3; ++i) {
        ++values[i];
        assert(!lie_q2_tile32_graph_map(bounds, tiles, count, 37, args, 4, grid, block, 0));
        --values[i]; ++refusals;
    }
    ++expected;
    assert(!lie_q2_tile32_graph_map(bounds, tiles, count, 37, args, 4, grid, block, 0)); ++refusals;
    assert(!lie_q2_tile32_device_map_valid(bounds, (int32_t *)bounds, count, 37)); ++refusals;
    assert(!lie_q2_tile32_device_map_valid(bounds, tiles, (uint32_t *)tiles, 37)); ++refusals;
    assert(!lie_q2_tile32_device_map_valid(bounds, tiles, count, 0)); ++refusals;
    assert(!lie_q2_tile32_device_map_valid(bounds, tiles, count, LIE_Q2_T32_MAX_TILES + 1u)); ++refusals;
    printf("{\"passed\":true,\"CPU_graph_contract_only\":true,\"refusals\":%u}\n", refusals);
    return 0;
}
