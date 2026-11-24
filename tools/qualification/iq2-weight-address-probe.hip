// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Original paired arithmetic at f783fedb, shared with the selected model.
#include "iq2-weight-address-probe.h"
#if !defined(LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER) || !LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER
#error "IQ2 addressing is a private numerical qualifier only"
#endif
#if LIE_IQ2_FEATURE_WIDE_TILE_ROWS != 128
#error "Only the reached BN128 feature-wide weight reader is under qualification"
#endif
#if LIE_IQ2_WEIGHT_ADDRESS_MODE != 1 && LIE_IQ2_WEIGHT_ADDRESS_MODE != 2
#error "Select one private IQ2 address mode: global32 or buffer32"
#endif
#include "../../kernels/hip/qwen_flash/iq2_weight_buffer.hpp"
#define LIE_IQ2_FEATURE_ADDRESS_QUALIFICATION 1
#if LIE_IQ2_WEIGHT_ADDRESS_MODE == 1
#define RoutedIq2FeatureWideKernel RoutedIq2WeightGlobal32Kernel
#define lie_hip_qwen_iq2_feature_wide128 lie_qualify_iq2_weight_global32
#else
#define RoutedIq2FeatureWideKernel RoutedIq2WeightBuffer32Kernel
#define lie_hip_qwen_iq2_feature_wide128 lie_qualify_iq2_weight_buffer32
#endif
#include "../../kernels/hip/qwen_flash/iq2_feature_wide.hip"
#undef lie_hip_qwen_iq2_feature_wide128
#undef RoutedIq2FeatureWideKernel
#undef LIE_IQ2_FEATURE_ADDRESS_QUALIFICATION
