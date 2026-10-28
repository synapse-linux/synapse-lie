// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Same paired arithmetic as iq2_feature_wide.hip; private output ownership only.
// See third_party/gufo-NOTICE and the original f783fedb provenance in that unit.
#include "iq2-feature-wave-output-probe.h"
#if !defined(LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER) || !LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER
#error "Wave-owned IQ2 output is not a normal model entry"
#endif
#if LIE_IQ2_FEATURE_WIDE_TILE_ROWS != 128
#error "Only the reached BN128 feature-wide instance is under qualification"
#endif
#define LIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFICATION 1
#define RoutedIq2FeatureWideKernel RoutedIq2WaveOutputKernel
#define lie_hip_qwen_iq2_feature_wide128 lie_qualify_iq2_feature_wave_output
#include "../../kernels/hip/qwen_flash/iq2_feature_wide.hip"
#undef lie_hip_qwen_iq2_feature_wide128
#undef RoutedIq2FeatureWideKernel
#undef LIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFICATION
