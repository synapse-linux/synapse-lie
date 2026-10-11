/* SPDX-License-Identifier: MIT */
#ifndef LIE_GGUF_SOURCE_H
#define LIE_GGUF_SOURCE_H
#include "lie/gguf.h"
#include "lie/weights.h"
#ifdef __cplusplus
extern "C" {
#endif
/* A bounded original-payload range that can flow through the shared C17
 * direct reader, pinned staging and CUDA upload path. The GGUF owner pins the
 * source file; it must outlive the range and every read using it. */
lie_status lie_gguf_tensor_weight_source(const lie_gguf_file *,size_t tensor,
    uint64_t offset,uint64_t bytes,lie_weight_source *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
