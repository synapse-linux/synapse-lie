/* SPDX-License-Identifier: MIT */
#ifndef LIE_TEST_ATTN_MULTI_DIAG_H
#define LIE_TEST_ATTN_MULTI_DIAG_H
#include <stdint.h>
typedef struct {
    uint32_t kind;
    char name[256];
    uint32_t grid_x,grid_y,grid_z,block_x,block_y,block_z,dynamic_shared_bytes;
} lie_test_multi_node;
typedef struct { uint32_t count;lie_test_multi_node nodes[64]; } lie_test_multi_trace;
#endif
