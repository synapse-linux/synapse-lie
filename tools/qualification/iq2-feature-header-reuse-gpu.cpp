// SPDX-License-Identifier: MIT
// Preserve the complete mixed-route numerical, graph, archive and timing fixture.
#include "iq2-qualification-common.hpp"
#include "iq2-feature-wide-probe.h"
#include "iq2-feature-header-reuse-probe.h"
#if !defined(LIE_IQ2_FEATURE_HEADER_REUSE_QUALIFIER) || !LIE_IQ2_FEATURE_HEADER_REUSE_QUALIFIER
#error "Private IQ2 header-reuse qualifier is required"
#endif
static_assert(LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS == 128);
static constexpr unsigned TileRows = 64;
static constexpr const char *operator_name = "iq2-feature-header-reuse-real";
[[maybe_unused]] static bool route(bool, const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b, void *stream) {
    return lie_hip_qwen_routed(r, b, stream);
}
#include "iq2-real-route-gpu.hpp"
