/* SPDX-License-Identifier: MIT */
/* Integer map/borrowed-entry contracts only, never a CPU model forward. */
#include "q2-tile32-map.h"
#include "iq2-real-route-fixture.h"
#include "q2-compact-real-counts-data.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static int32_t map[LIE_Q2_T32_MAX_TILES], saved[LIE_Q2_T32_MAX_TILES];
static uint64_t rows_checked, live_checked, padded_checked;
static uint32_t native_tiles, candidate_tiles;

static void check_fixture(unsigned ordinal, unsigned gather) {
    lie_iq2_real_fixture f;
    assert(lie_iq2_real_fixture_make(lie_q2_real_counts[ordinal], ordinal + 1, gather, &f));
    uint32_t count = UINT32_MAX;
    memset(map, 0x5a, sizeof(map));
    assert(lie_q2_tile32_map_make(f.bounds, 513, map, LIE_Q2_T32_MAX_TILES, &count));
    uint8_t visits[LIE_IQ2_REAL_PADDED] = {0};
    unsigned expected_tiles = 0;
    for (unsigned e = 0; e < 512; ++e) {
        const unsigned padded = (unsigned)(f.bounds[e + 1] - f.bounds[e]);
        const unsigned logical = lie_q2_real_counts[ordinal][e];
        for (unsigned tile = 0; tile < (padded + 31) / 32; ++tile) {
            assert(map[expected_tiles++] == (int32_t)(e | (tile << 16)));
            for (unsigned row = 0; row < 32 && tile * 32 + row < padded; ++row) {
                const unsigned local = tile * 32 + row;
                const unsigned at = (unsigned)f.bounds[e] + local;
                assert(!visits[at]++);
                if (local < logical) {
                    const int32_t slot = f.rows_out[at];
                    assert(slot >= 0 && f.expert_for_slot[slot] == e);
                    assert(f.input_for_slot[slot] == f.rows_in[at]);
                    ++live_checked;
                } else { assert(f.rows_out[at] == -1); ++padded_checked; }
                ++rows_checked;
            }
        }
    }
    assert(expected_tiles == count && count > 0);
    for (unsigned at = 0; at < f.padded_rows; ++at) assert(visits[at] == 1);
    for (unsigned at = count; at < LIE_Q2_T32_MAX_TILES; ++at)
        assert(map[at] == (int32_t)UINT32_C(0x5a5a5a5a));
    if (!gather) { native_tiles += f.route.down_tiles; candidate_tiles += count; }

    memcpy(saved, map, sizeof(map));
    uint32_t rejected = 0x12345678;
    assert(!lie_q2_tile32_map_make(f.bounds, 513, map, count - 1, &rejected));
    assert(rejected == 0x12345678 && !memcmp(saved, map, sizeof(map)));
}

static void check_invalid(void) {
    int32_t bounds[513] = {0}; uint32_t count = 0x12345678;
    memset(map, 0x5a, sizeof(map)); memcpy(saved, map, sizeof(map));
    assert(lie_q2_tile32_map_make(bounds, 513, map, LIE_Q2_T32_MAX_TILES, &count));
    assert(count == 0 && !memcmp(saved, map, sizeof(map)));
    count = 0x12345678;
    for (unsigned bad = 0; bad < 8; ++bad) {
        memset(bounds, 0, sizeof(bounds));
        if (bad == 0) bounds[0] = 16;
        if (bad == 1) bounds[1] = -1;
        if (bad == 2) bounds[1] = 1;
        if (bad == 3) bounds[1] = 2064;
        if (bad == 4) bounds[512] = LIE_Q2_T32_MAX_ROWS + 16;
        if (bad == 5) { bounds[1] = 32; bounds[2] = 16; }
        if (bad == 6) bounds[512] = INT32_MAX;
        assert(!lie_q2_tile32_map_make(bounds, bad == 7 ? 512 : 513,
                                      map, LIE_Q2_T32_MAX_TILES, &count));
        assert(count == 0x12345678 && !memcmp(saved, map, sizeof(map)));
    }
    memset(bounds, 0, sizeof(bounds));
    assert(!lie_q2_tile32_map_make(bounds, 513, bounds, 513, &count));
    assert(!lie_q2_tile32_map_make(bounds, 513, map, 0, &count));
    assert(!lie_q2_tile32_map_make(bounds, 513, map, LIE_Q2_T32_MAX_TILES + 1u, &count));
    assert(!lie_q2_tile32_map_make(NULL, 513, map, LIE_Q2_T32_MAX_TILES, &count));
    assert(!lie_q2_tile32_map_make(bounds, 513, map, LIE_Q2_T32_MAX_TILES, (uint32_t *)map));
    assert(!lie_q2_tile32_map_make(bounds, 513, map, LIE_Q2_T32_MAX_TILES, (uint32_t *)bounds));
    assert(!lie_q2_tile32_map_make((const int32_t *)(uintptr_t)(UINTPTR_MAX - 3),
                                  513, map, LIE_Q2_T32_MAX_TILES, &count));
    assert(count == 0x12345678 && !memcmp(saved, map, sizeof(map)));
}

static void check_plan(void) {
    lie_qwen_routed_request r = {LIE_QWEN_ROUTED_Q2_SCALED_HALF, 10, 32, 37, 2560, 640, false};
    lie_qwen_routed_bindings b = {(void *)0x10000, NULL, (void *)0x20000,
        (float *)0x30000, NULL, (int32_t *)0x40000, (int32_t *)0x50000,
        (int32_t *)0x60000, (int32_t *)0x60000, NULL, (void *)0x70000};
    lie_qwen_routed_plan p;
    assert(!lie_qwen_routed_plan_make(&r, &p)); /* No production admission. */
    assert(lie_q2_tile32_plan_make(&r, &b, &p));
    assert(p.tile_rows == 32 && p.grid.x == 20 && p.grid.y == 37 &&
           p.grid.z == 1 && p.grid.threads == 256 && p.last_error_query);
    const lie_qwen_routed_plan good = p;
    for (unsigned bad = 0; bad < 16; ++bad) {
        lie_qwen_routed_request q = r; lie_qwen_routed_bindings v = b;
        if (bad == 0) q.tile_rows = 48;
        if (bad == 1) q.operation = LIE_QWEN_ROUTED_Q2;
        if (bad == 2) q.storage_type = 16;
        if (bad == 3) q.m = 2559;
        if (bad == 4) q.k = 768;
        if (bad == 5) q.tiles = 0;
        if (bad == 6) q.tiles = LIE_Q2_T32_MAX_TILES + 1u;
        if (bad == 7) q.packed = true;
        if (bad == 8) v.rows_in = (int32_t *)0x80000;
        if (bad == 9) v.output_half = NULL;
        if (bad == 10) v.input = (void *)0x20002;
        if (bad == 11) v.inverse = NULL;
        if (bad == 12) v.output = (void *)0x90000;
        if (bad == 13) v.weights = (void *)0x10002;
        if (bad == 14) v.up = (void *)0xa0000;
        if (bad == 15) v.swiglu_gate = (float *)0xb0000;
        assert(!lie_q2_tile32_plan_make(&q, &v, &p));
        assert(!memcmp(&p, &good, sizeof(p)));
    }
    assert(!lie_q2_tile32_plan_make(NULL, &b, &p));
    assert(!lie_q2_tile32_plan_make(&r, NULL, &p));
    assert(!lie_q2_tile32_plan_make(&r, &b, NULL));
}

int main(void) {
    check_invalid(); check_plan();
    for (unsigned ordinal = 0; ordinal < 48; ++ordinal)
        for (unsigned gather = 0; gather < 2; ++gather) check_fixture(ordinal, gather);
    printf("{\"passed\":true,\"CPU_integer_only\":true,\"banks\":48,\"gather_modes\":2,"
           "\"rows_checked\":%llu,\"live_checked\":%llu,\"padding_checked\":%llu,"
           "\"native48_descriptors\":%u,\"candidate32_descriptors\":%u}\n",
           (unsigned long long)rows_checked, (unsigned long long)live_checked,
           (unsigned long long)padded_checked, native_tiles, candidate_tiles);
    return 0;
}
