/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_OUTPUT_Q8_GRAPH_H
#define LIE_QUALIFICATION_OUTPUT_Q8_GRAPH_H
#include "output-q8-address.h"
#include <string.h>

typedef struct {
  const void *weights, *input;
  void *output;
  uint32_t rows;
} lie_output_q8_graph_binding;

static inline bool lie_output_q8_graph_binding_valid(const lie_output_q8_graph_binding *b) {
  lie_qwen_f16_projection_plan p;
  if (!b || !lie_output_q8_binding_plan(b->weights, b->input, b->output,
      b->rows, 2560, 6144, &p)) return false;
  const uintptr_t base[3] = {(uintptr_t)b->weights, (uintptr_t)b->input, (uintptr_t)b->output};
  const uint64_t bytes[3] = {LIE_OUTPUT_Q8_BYTES, (uint64_t)b->rows * 6144 * 2,
                            (uint64_t)b->rows * 2560 * 4};
  for (unsigned i = 0; i < 3; ++i)
    for (unsigned j = 0; j < i; ++j)
      if (base[i] < base[j] + bytes[j] && base[j] < base[i] + bytes[i]) return false;
  return true;
}

/* HIP exposes pointers to its owned host argument values. Never dereference
 * the GPU addresses stored inside them. The frozen ELF metadata fixes sizes. */
static inline bool lie_output_q8_graph_node(const lie_output_q8_graph_binding *b,
    const void *const *args, size_t count, const uint32_t grid[3],
    const uint32_t block[3], size_t dynamic_lds) {
  if (!lie_output_q8_graph_binding_valid(b) || !args || count != 12 || !grid ||
      !block || dynamic_lds || grid[0] != (b->rows + 127) / 128 || grid[1] != 10 ||
      grid[2] != 1 || block[0] != 256 || block[1] != 1 || block[2] != 1) return false;
  const uint64_t words[11] = {(uintptr_t)b->weights, (uintptr_t)b->input,
    (uintptr_t)b->output, b->rows, 2560, 6144, 0, 0, 0, 0, 0};
  const unsigned char empty[72] = {0};
  for (unsigned i = 0; i < 11; ++i)
    if (!args[i] || memcmp(args[i], &words[i], 8)) return false;
  return args[11] && memcmp(args[11], empty, sizeof(empty)) == 0;
}
#endif
