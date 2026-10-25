/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_Q8_REGISTER_EVEN_GRAPH_H
#define LIE_QUALIFY_HC_Q8_REGISTER_EVEN_GRAPH_H
#include "lie/qwen_hc_q8_norm_view.h"
#include "lie/qwen_f16_projection.h"
#include <string.h>

/* Private CPU checker for borrowed HIP argument values after the exact
 * captured function name and its frozen ABI have been identified. It never
 * dereferences a device pointer; args[] points to HIP-owned host values. */
static inline bool lie_hqre_arg(const void *actual, const void *expected,
                                size_t bytes) {
  return actual && memcmp(actual, expected, bytes) == 0;
}

static inline bool lie_hqre_graph_node(const lie_qwen_hqv_binding *b,
    unsigned stage, const void *const *args, const uint32_t grid[3],
    const uint32_t block[3], size_t dynamic_lds) {
  if (!lie_qwen_hqv_valid(b) || !args || !grid || !block || stage > 2 ||
      dynamic_lds || grid[2] != 1 || block[1] != 1 || block[2] != 1)
    return false;
  const uint32_t parts = 3, hidden = 2560;
  const float eps = 1.0e-6f;
  const int m = 320, k = 10240, rows = (int)b->rows;
  const size_t batch = b->rows;
  lie_qwen_hc_down_chain_bindings down = {
      b->span[LIE_QWEN_HQV_DOWN_W].data, b->span[LIE_QWEN_HQV_NORM_HALF].data,
      (float *)b->span[LIE_QWEN_HQV_LOW].data,
      b->span[LIE_QWEN_HQV_LOW_HALF].data,
      b->span[LIE_QWEN_HQV_DOWN_W].bytes,
      b->span[LIE_QWEN_HQV_NORM_HALF].bytes,
      b->span[LIE_QWEN_HQV_LOW].bytes,
      b->span[LIE_QWEN_HQV_LOW_HALF].bytes, b->rows, 320, 10240, 4};
  lie_qwen_hc_down_chain_plan dp;
  lie_qwen_f16_projection_plan mp;
  if (!lie_qwen_hc_down_chain_plan_make(&down, &dp) ||
      !lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_HC_MIX_RAW_Q8,
          b->rows, 10240, 320, &mp)) return false;
  const uint32_t gx[] = {b->rows, dp.grid_x, mp.grid_x};
  const uint32_t gy[] = {1, dp.grid_y, mp.grid_y};
  const uint32_t threads[] = {256, dp.threads, mp.threads};
  if (grid[0] != gx[stage] || grid[1] != gy[stage] ||
      block[0] != threads[stage]) return false;
#define LIE_HQRE_P(i, slot) \
  lie_hqre_arg(args[i], &b->span[LIE_QWEN_HQV_##slot].data, sizeof(void *))
#define LIE_HQRE_V(i, value) lie_hqre_arg(args[i], &(value), sizeof(value))
  bool valid;
  if (stage == 0)
    valid = LIE_HQRE_P(0, RES) && LIE_HQRE_P(1, BLOCK) &&
      LIE_HQRE_P(2, INJECT) && LIE_HQRE_V(3, parts) &&
      LIE_HQRE_P(4, GAMMA) && LIE_HQRE_P(5, NORMAL) &&
      LIE_HQRE_P(6, NORM_HALF) && LIE_HQRE_V(7, hidden) &&
      LIE_HQRE_V(8, eps) && LIE_HQRE_P(9, NEXT_W) &&
      LIE_HQRE_P(10, NEXT) && LIE_HQRE_P(11, SCALES);
  else if (stage == 1)
    valid = LIE_HQRE_P(0, DOWN_W) && LIE_HQRE_P(1, NORM_HALF) &&
      LIE_HQRE_P(2, LOW) && LIE_HQRE_V(3, m) && LIE_HQRE_V(4, k) &&
      LIE_HQRE_V(5, rows) && LIE_HQRE_V(6, k) && LIE_HQRE_V(7, k) &&
      LIE_HQRE_P(8, LOW_HALF) && LIE_HQRE_V(9, dp.scale);
  else
    valid = LIE_HQRE_P(0, UP_W) && LIE_HQRE_P(1, LOW_HALF) &&
      LIE_HQRE_P(2, MIX) && LIE_HQRE_V(3, batch) && LIE_HQRE_P(4, RES) &&
      LIE_HQRE_P(5, MIX_HALF) && LIE_HQRE_P(6, Q8) &&
      LIE_HQRE_P(7, GAMMA) && LIE_HQRE_P(8, SCALES);
#undef LIE_HQRE_V
#undef LIE_HQRE_P
  return valid;
}

/* Node ID = arm * 3 + stage; both chains are captured on one ordered stream. */
static inline bool lie_hqre_graph_edges(const unsigned (*edges)[2], size_t n) {
  if (!edges || n != 5) return false;
  unsigned seen = 0;
  for (size_t i = 0; i < n; ++i) {
    const unsigned a = edges[i][0], z = edges[i][1];
    if (a >= 5 || z != a + 1 || (seen & (1u << a))) return false;
    seen |= 1u << a;
  }
  return seen == 31;
}
#endif
