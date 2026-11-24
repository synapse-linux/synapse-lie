/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_ENGRAM_INTERNAL_H
#define LIE_DEEPSEEK41_ENGRAM_INTERNAL_H
#include "lie/deepseek41_model.h"

lie_status lie_deepseek41_engram_create(const lie_gguf_file *, const lie_deepseek41_config *,
    const lie_deepseek41_weight_layout *, const lie_row_reader_options *,
    lie_deepseek41_engram **, lie_error *);
#endif
