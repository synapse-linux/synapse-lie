// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Exact R582/R587 global32 numerical body; original f783fedb provenance is
// retained in iq2_feature_wide.hip and third_party/gufo-NOTICE.
#if (!defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC) || \
     !LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC) && \
    (!defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED) || !LIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED)
#error "IQ2 global32 requires qualified normal delivery or private comparison"
#endif
#if LIE_IQ2_FEATURE_WIDE_TILE_ROWS != 128
#error "Only the qualified BN128 original-IQ2 address reader is supported"
#endif
#if defined(LIE_IQ2_WEIGHT_ADDRESS_MODE) && LIE_IQ2_WEIGHT_ADDRESS_MODE != 1
#error "The model comparison cannot bind the rejected buffer32 reader"
#endif
#include "iq2_weight_buffer.hpp"
#define LIE_IQ2_FEATURE_ADDRESS_QUALIFICATION 1
#ifndef LIE_IQ2_WEIGHT_ADDRESS_MODE
#define LIE_IQ2_WEIGHT_ADDRESS_MODE 1
#endif
#define RoutedIq2FeatureWideKernel RoutedIq2WeightGlobal32Kernel
#define lie_hip_qwen_iq2_feature_wide128 lie_hip_qwen_iq2_weight_global32
#include "iq2_feature_wide.hip"
#undef lie_hip_qwen_iq2_feature_wide128
#undef RoutedIq2FeatureWideKernel
#undef LIE_IQ2_WEIGHT_ADDRESS_MODE
#undef LIE_IQ2_FEATURE_ADDRESS_QUALIFICATION
