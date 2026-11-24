/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_EXPERT_SOURCES_INTERNAL_H
#define LIE_DEEPSEEK41_EXPERT_SOURCES_INTERNAL_H
#include "lie/deepseek41_expert_sources.h"
lie_status lie_deepseek41_expert_sources_build(
    const lie_deepseek41_gguf_catalog *,const lie_gguf_stats *,int source_fd,
    uint64_t model_domain,uint64_t descriptor_budget_bytes,
    lie_deepseek41_expert_sources **,lie_error *);
#endif
