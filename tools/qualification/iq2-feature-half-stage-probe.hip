// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Private producer-side rounded operands over the retained IQ2 paired body.
// See third_party/gufo-NOTICE and iq2_feature_wide.hip for the MIT parent pin.
#if !defined(LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER) || !LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER
#error "Rounded IQ2 operand staging is not a normal model entry"
#endif
#if LIE_IQ2_FEATURE_WIDE_TILE_ROWS != 128
#error "This experiment is limited to the reached BN128 paired feature body"
#endif
#define LIE_IQ2_FEATURE_HALF_STAGE_QUALIFICATION 1
#define RoutedIq2FeatureWideKernel RoutedIq2FeatureHalfStageKernel
#define lie_hip_qwen_iq2_feature_wide128 lie_qualify_iq2_feature_half_stage
#include "../../kernels/hip/qwen_flash/iq2_feature_wide.hip"
#undef lie_hip_qwen_iq2_feature_wide128
#undef RoutedIq2FeatureWideKernel
#undef LIE_IQ2_FEATURE_HALF_STAGE_QUALIFICATION
