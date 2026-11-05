/* SPDX-License-Identifier: MIT */
#include "q8-subwave-pairs-graph.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    unsigned accepted = 0, refused = 0;
    for (unsigned shape = 0; shape < 2; ++shape) {
        const uint32_t m = shape ? 13312 : 16384;
        lie_qwen_dense_request request = {8, 2560, m, 1, false, 0};
        lie_q8_subwave_pairs_binding binding = {(const void *)0x10000000,
            (const void *)0x20000000, (float *)0x21000000, (size_t)m * 80 * 34, 80 * 36, (size_t)m * 4};
        for (unsigned arm = 0; arm < 2; ++arm) {
            uintptr_t values[3] = {(uintptr_t)binding.weights, (uintptr_t)binding.input, (uintptr_t)binding.output};
            void *args[3] = {&values[0], &values[1], &values[2]};
            uint32_t grid[3] = {arm ? m / 2 : m, 1, 1}, block[3] = {arm ? 32 : 64, 1, 1};
            assert(lie_q8_subwave_pairs_graph_node(&binding, &request, arm, args, 3, grid, block, 0));
            ++accepted;
            for (unsigned defect = 0; defect < 13; ++defect) {
                uint32_t bad_grid[3] = {grid[0], 1, 1}, bad_block[3] = {block[0], 1, 1};
                void *bad_args[3] = {args[0], args[1], args[2]};
                unsigned role = arm;
                size_t count = 3, lds = 0;
                switch (defect) {
                    case 0: role = 2; break;
                    case 1: --bad_grid[0]; break;
                    case 2: bad_grid[1] = 2; break;
                    case 3: bad_grid[2] = 2; break;
                    case 4: bad_block[0] = arm ? 64 : 32; break;
                    case 5: bad_block[1] = 2; break;
                    case 6: bad_block[2] = 2; break;
                    case 7: count = 2; break;
                    case 8: lds = 4; break;
                    case 9: bad_args[1] = 0; break;
                    case 10: bad_args[0] = args[1]; break;
                    case 11: bad_args[1] = args[2]; break;
                    case 12: bad_args[2] = args[0]; break;
                }
                assert(!lie_q8_subwave_pairs_graph_node(&binding, &request, role, bad_args, count, bad_grid, bad_block, lds));
                ++refused;
            }
        }
    }
    assert(accepted == 4 && refused == 52);
    puts("{\"CPU_only\":true,\"graph_views_accepted\":4,\"wrong_graph_views_refused\":52}");
    return 0;
}
