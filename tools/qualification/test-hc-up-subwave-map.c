/* SPDX-License-Identifier: MIT */
/* Synthetic integer schedule and ordered-addition-tree proof only.
 * This does not execute GPU code, model inference or a performance test.
 */
#include "hc-up-subwave-map.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct expression {
    unsigned char token[63];
    unsigned length;
} expression;

static expression add(expression left, expression right) {
    expression out = {{0}, left.length + right.length + 1U};
    assert(out.length <= sizeof out.token);
    memcpy(out.token, left.token, left.length);
    memcpy(out.token + left.length, right.token, right.length);
    out.token[out.length - 1U] = 32U; /* Exact ordered-add node. */
    return out;
}

static void reduction_tree(void) {
    expression native[32] = {0}, grouped[16] = {0}, old[32];
    for (unsigned lane = 0; lane < 32; ++lane) {
        native[lane].token[0] = (unsigned char)lane;
        native[lane].length = 1;
    }
    for (unsigned lane = 0; lane < 16; ++lane)
        grouped[lane] = add(native[lane], native[lane + 16]);
    /* Original WaveSum, including the first XOR16 addition. */
    for (unsigned offset = 16; offset; offset >>= 1U) {
        memcpy(old, native, sizeof native);
        for (unsigned lane = 0; lane < 32; ++lane)
            native[lane] = add(old[lane], old[lane ^ offset]);
    }
    /* Candidate has already performed original low+high, in that order. */
    for (unsigned offset = 8; offset; offset >>= 1U) {
        memcpy(old, grouped, sizeof grouped);
        for (unsigned lane = 0; lane < 16; ++lane)
            grouped[lane] = add(old[lane], old[lane ^ offset]);
    }
    for (unsigned lane = 0; lane < 16; ++lane) {
        assert(grouped[lane].length == 63 && native[lane].length == 63);
        assert(!memcmp(grouped[lane].token, native[lane].token, 63));
    }
}

int main(void) {
    unsigned char *seen = calloc((size_t)LIE_HCU_HIDDEN * LIE_HCU_RANK, 1);
    unsigned owners[LIE_HCU_HIDDEN] = {0}, inject[LIE_HCU_HIDDEN] = {0};
    assert(seen);
    size_t elements = 0, threads = 0;
    for (unsigned block = 0; block < LIE_HCU_BLOCKS; ++block) {
        for (unsigned tid = 0; tid < LIE_HCU_THREADS; ++tid) {
            lie_hcu_subwave_map map;
            assert(lie_hcu_subwave_map_make(block, tid, &map));
            ++threads;
            assert(map.hidden < LIE_HCU_HIDDEN);
            if (map.store_owner) ++owners[map.hidden];
            for (unsigned chain = 0; chain < 2; ++chain) {
                const unsigned lane = (tid & 15U) + chain * 16U;
                unsigned count = 0;
                /* Independent original vector walk: no candidate formula. */
                for (unsigned base = lane * 4; base < LIE_HCU_RANK; base += 128U) {
                    for (unsigned component = 0; component < 4; ++component) {
                        unsigned index = UINT32_MAX;
                        assert(lie_hcu_subwave_element(&map, chain, count, component, &index));
                        assert(index == base + component && index < LIE_HCU_RANK);
                        assert(seen[(size_t)map.hidden * LIE_HCU_RANK + index]++ == 0);
                        ++elements;
                    }
                    ++count;
                }
                unsigned unchanged = UINT32_MAX;
                assert(!lie_hcu_subwave_element(&map, chain, count, 0, &unchanged));
                assert(unchanged == UINT32_MAX);
            }
            /* Injection retains the original ten blocks, all 256 threads. */
            if (block < 10U) ++inject[block * 256U + tid];
        }
    }
    assert(threads == 40960 && elements == 819200);
    for (unsigned h = 0; h < LIE_HCU_HIDDEN; ++h) {
        assert(owners[h] == 1 && inject[h] == 1);
        for (unsigned i = 0; i < LIE_HCU_RANK; ++i)
            assert(seen[(size_t)h * LIE_HCU_RANK + i] == 1);
    }
    lie_hcu_subwave_map map = {0}, before = map;
    assert(!lie_hcu_subwave_map_make(160, 0, &map));
    assert(map.hidden == before.hidden && map.low_lane == before.low_lane &&
           map.high_lane == before.high_lane && map.store_owner == before.store_owner);
    assert(!lie_hcu_subwave_map_make(0, 256, &map));
    assert(!lie_hcu_subwave_map_make(UINT32_MAX, UINT32_MAX, &map));
    assert(!lie_hcu_subwave_map_make(0, 0, NULL));
    assert(lie_hcu_subwave_map_make(0, 0, &map));
    unsigned untouched = UINT32_MAX;
    assert(!lie_hcu_subwave_element(&map, 2, 0, 0, &untouched));
    assert(!lie_hcu_subwave_element(&map, 0, 0, 4, &untouched));
    assert(!lie_hcu_subwave_element(NULL, 0, 0, 0, &untouched));
    assert(!lie_hcu_subwave_element(&map, 0, 0, 0, NULL));
    assert(untouched == UINT32_MAX);
    reduction_tree();
    free(seen);
    puts("{\"passed\":true,\"CPU_only\":true,\"GPU_used\":false,\"physical_threads\":40960,\"input_coordinates\":819200,\"output_owners\":2560,\"injection_owners\":2560,\"ordered_32_leaf_trees\":16,\"model_inference\":false,\"performance_assessed\":false}");
    return 0;
}
