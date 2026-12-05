/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_INDEXER_PACKED_H
#define LIE_QWEN_INDEXER_PACKED_H
#include "lie/qwen_indexer_pair.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_QWEN_INDEXER_PACKED_SCRATCH_BYTES 34611200u
#define LIE_QWEN_INDEXER_PACKED_SCRATCH_ALIGNMENT 32u

/* The extra workspace is appended to the ordinary score allocation, and
 * shares its lifetime and ordered stream. Unsupported layouts use native. */
size_t lie_qwen_indexer_packed_scratch_bytes(uint32_t rows, uint32_t mask_words);
bool lie_qwen_indexer_packed_prefill_select(const lie_qwen_indexer_pair_request *);
bool lie_qwen_indexer_packed_workspace(const lie_qwen_indexer_pair_binding *,
    uint32_t start, size_t score_storage_bytes, void **workspace);
/* A full PP2048 binding owns the complete query and mask spans but borrows
 * one 512-row score buffer. The four slices share already-pooled keys. */
bool lie_qwen_indexer_packed_chunk_workspace(const lie_qwen_indexer_pair_binding *,
    uint32_t start, size_t score_storage_bytes, void **workspace);

/* Enqueue only. A refusal submits no work. After a successful binding,
 * an enqueue failure must never fall back to another score producer. */
bool lie_hip_qwen_indexer_packed_f16(const lie_qwen_indexer_pair_binding *,
    uint32_t start, size_t score_storage_bytes, void *stream);
bool lie_hip_qwen_indexer_packed_f16_chunk(const lie_qwen_indexer_pair_binding *,
    uint32_t start, size_t score_storage_bytes, void *stream);

#ifdef __cplusplus
}
#endif
#endif
