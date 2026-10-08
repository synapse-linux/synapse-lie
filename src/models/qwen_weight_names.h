/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_WEIGHT_NAMES_H
#define LIE_QWEN_WEIGHT_NAMES_H
#include "lie/weights.h"
#include <stdint.h>

/* TensorFold v0.6.1 qwen4_exp/cuda/weights.py::load chooses these two
 * prefixes independently, by the presence of the embedding key. They are
 * metadata-only decisions and remain fixed for one pinned weight index. */
typedef struct { const char *model,*outer; } lie_qwen_weight_names;
static inline lie_qwen_weight_names lie_qwen_weight_names_select(const lie_weight_index *index) {
    const int outer=lie_weight_index_find(index,"language_model.model.embed_tokens.weight")!=SIZE_MAX;
    const int nested=lie_weight_index_find(index,"model.language_model.embed_tokens.weight")!=SIZE_MAX;
    return (lie_qwen_weight_names){
        .model=outer?(nested?"language_model.model.language_model.":"language_model.model."):
                     (nested?"model.language_model.":"model."),
        .outer=outer?"language_model.":""
    };
}
#endif
