/* SPDX-License-Identifier: MIT */
/* Mutate the actual host graph parser; GPU addresses remain opaque values. */
#include "output-q8-address-graph.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
  lie_output_q8_graph_binding b = {(void *)(uintptr_t)0x100000000ULL,
    (void *)(uintptr_t)0x200000000ULL, (void *)(uintptr_t)0x300000000ULL, 2048};
  assert(lie_output_q8_graph_binding_valid(&b));
  unsigned char values[12][72] = {{0}};
  const void *args[12];
  const uint64_t words[11] = {(uintptr_t)b.weights, (uintptr_t)b.input, (uintptr_t)b.output,
    2048, 2560, 6144, 0, 0, 0, 0, 0};
  for (unsigned i = 0; i < 12; ++i) {
    args[i] = values[i];
    if (i < 11) memcpy(values[i], &words[i], 8);
  }
  uint32_t grid[3] = {16, 10, 1}, block[3] = {256, 1, 1};
  unsigned refused = 0;
#define VALID() lie_output_q8_graph_node(&b, args, 12, grid, block, 0)
  assert(VALID());
  for (unsigned i = 0; i < 12; ++i) {
    for (unsigned j = 0; j < (i == 11 ? 72u : 8u); ++j) {
      values[i][j] ^= 1; assert(!VALID()); values[i][j] ^= 1; ++refused;
    }
    args[i] = NULL; assert(!VALID()); args[i] = values[i]; ++refused;
  }
  for (unsigned i = 0; i < 3; ++i) {
    grid[i]++; assert(!VALID()); grid[i]--; ++refused;
    block[i]++; assert(!VALID()); block[i]--; ++refused;
  }
  assert(!lie_output_q8_graph_node(&b, args, 11, grid, block, 0));
  assert(!lie_output_q8_graph_node(&b, args, 13, grid, block, 0));
  assert(!lie_output_q8_graph_node(&b, args, 12, grid, block, 16));
  assert(!lie_output_q8_graph_node(NULL, args, 12, grid, block, 0));
  assert(!lie_output_q8_graph_node(&b, NULL, 12, grid, block, 0));
  assert(!lie_output_q8_graph_node(&b, args, 12, NULL, block, 0));
  assert(!lie_output_q8_graph_node(&b, args, 12, grid, NULL, 0));
  refused += 7;
  lie_output_q8_graph_binding bad = b;
  bad.output = (void *)b.input; assert(!lie_output_q8_graph_binding_valid(&bad));
  bad = b; bad.input = (void *)((uintptr_t)b.weights + 16); assert(!lie_output_q8_graph_binding_valid(&bad));
  bad = b; bad.rows = 0; assert(!lie_output_q8_graph_binding_valid(&bad));
  bad = b; bad.output = (void *)(UINTPTR_MAX & ~(uintptr_t)15); assert(!lie_output_q8_graph_binding_valid(&bad));
  refused += 4;
  assert(VALID());
#undef VALID
  printf("{\"GPU_used\":false,\"full_frame_bytes\":160,\"arguments\":12,\"refused_bad_graph_contracts\":%u}\n", refused);
}
