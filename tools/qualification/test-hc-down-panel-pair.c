/* SPDX-License-Identifier: MIT */
/* C17 geometry/borrowed ABI/graph checks, never numerical model execution. */
#include "hc-down-panel-pair-graph.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    const lie_qwen_hc_down_chain_bindings valid = {
        (void *)(uintptr_t)0x10000000, (void *)(uintptr_t)0x20000000,
        (float *)(uintptr_t)0x30000000, (void *)(uintptr_t)0x40000000,
        320u*10240u*2u, 2048u*10240u*2u, 2048u*320u*4u, 2048u*320u*2u,
        2048, 320, 10240, 4};
    unsigned refused = 0, tiles = 0, elements = 0;
    unsigned char covered[5][64] = {{0}};
    static unsigned char output_coverage[320*2048];
    for (unsigned group = 0; group < 3; ++group) {
        for (unsigned panel = 0; panel < 2; ++panel) {
            unsigned origin = 0xdeadbeef;
            if (group == 2 && panel == 1) {
                assert(!lie_hcd_panel_origin(group, panel, &origin));
                assert(origin == 0xdeadbeef); ++refused;
                continue;
            }
            assert(lie_hcd_panel_origin(group, panel, &origin));
            assert(origin == (2 * group + panel) * 64);
            for (unsigned token = 0; token < 64; ++token) {
                assert(!covered[origin/64][token]++); ++tiles;
                /* The original four M waves, two N waves and all 32 lanes
                 * publish every element once; the tail is feature-panel 4. */
                for (unsigned wave = 0; wave < 8; ++wave)
                    for (unsigned lane = 0; lane < 32; ++lane)
                        for (unsigned e = 0; e < 8; ++e) {
                            const unsigned m = origin + (wave%4)*16 + (lane&15);
                            const unsigned t = token*32 + (wave/4)*16 + 2*e + (lane>>4);
                            assert(m < 320 && t < 2048);
                            assert(!output_coverage[t*320+m]++); ++elements;
                        }
            }
        }
    }
    assert(tiles == 320 && elements == 320*2048);
    for (unsigned i = 0; i < 320*2048; ++i) assert(output_coverage[i] == 1);
    for (unsigned m = 0; m < 5; ++m)
        for (unsigned n = 0; n < 64; ++n) assert(covered[m][n] == 1);
    unsigned origin = 17;
    assert(!lie_hcd_panel_origin(3, 0, &origin) && origin == 17); ++refused;
    assert(!lie_hcd_panel_origin(0, 2, &origin) && origin == 17); ++refused;
    assert(!lie_hcd_panel_origin(UINT32_MAX, UINT32_MAX, &origin) && origin == 17); ++refused;
    assert(!lie_hcd_panel_origin(0, 0, NULL)); ++refused;
    const lie_qwen_hc_down_chain_plan sentinel = {19, 23, 29, 1.0f};
    for (unsigned arm = 0; arm < 2; ++arm) {
        lie_qwen_hc_down_chain_plan plan = sentinel;
        assert(lie_hcd_panel_plan_make(&valid, arm, &plan));
        assert(plan.grid_x == (arm ? 3u : 5u) && plan.grid_y == 64 &&
               plan.threads == 256 && plan.scale == 0.25f);
        assert(!lie_hcd_panel_plan_make(&valid, arm, NULL)); ++refused;
        for (unsigned variant = 2; variant < 5; ++variant) {
            plan = sentinel;
            assert(!lie_hcd_panel_plan_make(&valid, variant, &plan));
            assert(!memcmp(&plan, &sentinel, sizeof plan)); ++refused;
        }
        lie_qwen_hc_down_chain_bindings b = valid;
        void *args[] = {&b.weights, &b.input, &b.activated, &b.half};
        uint32_t grid[] = {arm ? 3u : 5u, 64, 1}, block[] = {256, 1, 1};
        assert(lie_hcd_panel_graph_node(&b, args, 4, grid, block, 0, arm));
#define REFUSE(B,A,N,G,T,L,V) do { \
    assert(!lie_hcd_panel_graph_node(B,A,N,G,T,L,V)); ++refused; \
} while (0)
        REFUSE(NULL,args,4,grid,block,0,arm);
        REFUSE(&b,NULL,4,grid,block,0,arm);
        REFUSE(&b,args,4,NULL,block,0,arm);
        REFUSE(&b,args,4,grid,NULL,0,arm);
        REFUSE(&b,args,4,grid,block,1,arm);
        REFUSE(&b,args,10,grid,block,0,arm);
        REFUSE(&b,args,4,grid,block,0,2);
        for (unsigned i = 0; i < 3; ++i) {
            grid[i] ^= 1; REFUSE(&b,args,4,grid,block,0,arm); grid[i] ^= 1;
            block[i] ^= 1; REFUSE(&b,args,4,grid,block,0,arm); block[i] ^= 1;
        }
        for (unsigned i = 0; i < 4; ++i) {
            void *saved = args[i]; args[i] = NULL;
            REFUSE(&b,args,4,grid,block,0,arm); args[i] = saved;
            unsigned char wrong[sizeof(void *)];
            memcpy(wrong, saved, sizeof wrong); wrong[0] ^= 1; args[i] = wrong;
            REFUSE(&b,args,4,grid,block,0,arm); args[i] = saved;
        }
        b.rows = 2047; REFUSE(&b,args,4,grid,block,0,arm); b = valid;
        b.input = b.weights; REFUSE(&b,args,4,grid,block,0,arm);
#undef REFUSE
    }
    printf("{\"passed\":true,\"GPU_used\":false,\"native_tiles\":%u,"
           "\"output_coordinates\":%u,\"refusals\":%u,"
           "\"unwritten_plans_preserved\":true}\n", tiles, elements, refused);
    return 0;
}
