// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Current shared paired body; upstream MIT pin f783fedb and gufo-NOTICE apply.
#include "iq2-feature-header-reuse-probe.h"
#if !defined(LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER) || !LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER
#error "IQ2 header reuse requires explicit numerical qualification"
#endif
#if LIE_IQ2_FEATURE_WIDE_TILE_ROWS != 128
#error "IQ2 header reuse is limited to the reached BN128 feature-wide body"
#endif
#define LIE_IQ2_FEATURE_HEADER_REUSE_QUALIFICATION 1
#define RoutedIq2FeatureWideKernel RoutedIq2FeatureHeaderReuseKernel
#define lie_hip_qwen_iq2_feature_wide128 lie_qualify_iq2_feature_header_reuse
#include "../../kernels/hip/qwen_flash/iq2_feature_wide.hip"
#undef lie_hip_qwen_iq2_feature_wide128
#undef RoutedIq2FeatureWideKernel
#undef LIE_IQ2_FEATURE_HEADER_REUSE_QUALIFICATION
