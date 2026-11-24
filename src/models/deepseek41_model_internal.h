/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_MODEL_INTERNAL_H
#define LIE_DEEPSEEK41_MODEL_INTERNAL_H
#include "lie/deepseek41_model.h"

struct lie_deepseek41_model_metadata {
    lie_gguf_file *file;
    lie_deepseek41_config config;
    lie_deepseek41_gguf_catalog catalog;
    lie_gguf_stats stats;
    lie_deepseek41_expert_sources *sources;
};

#endif
