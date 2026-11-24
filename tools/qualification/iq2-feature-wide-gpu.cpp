// SPDX-License-Identifier: MIT
// Complete real-count mixed prefill operator; original archive/FP64 helpers.
#include "iq2-qualification-common.hpp"
#include "iq2-feature-wide-probe.h"
#ifndef LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC
#error "Private numerical qualification mode is required"
#endif
#if LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS!=64 && LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS!=128
#error "A reached token width is required"
#endif
static constexpr unsigned TileRows=64;
static constexpr const char*operator_name="iq2-feature-wide-real";
// Used by the preserved default fixture branch only; the feature branch
// selects each real wide/tail binding explicitly.
[[maybe_unused]] static bool route(bool,const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings*b,void*s){return lie_hip_qwen_routed(r,b,s);}
#include "iq2-real-route-gpu.hpp"
