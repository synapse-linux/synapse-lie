// SPDX-License-Identifier: MIT
// Full original numerical/FP64/graph/mixed-route oracle; address reader axis only.
#include "iq2-qualification-common.hpp"
#include "iq2-feature-wide-probe.h"
#include "iq2-weight-address-probe.h"
#include "iq2-weight-qualification.h"
static_assert(LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS==128);
static constexpr unsigned TileRows=64;
static constexpr const char *operator_name=LIE_IQ2_WEIGHT_OPERATOR;
[[maybe_unused]] static bool route(bool,const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b,void *stream) {
  return lie_hip_qwen_routed(r,b,stream);
}
#include "iq2-real-route-gpu.hpp"
