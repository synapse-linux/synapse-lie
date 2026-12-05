/* SPDX-License-Identifier: MIT */
#include "lie/qwen_indexer_packed.h"

enum {
    chunk = 2048,
    slice = 512,
    pitch = 65600,
    mask_pitch = pitch / 32,
    first_frontier = 196608,
    last_frontier = 262144
};

static bool supported_frontier(uint32_t start) {
    return start % chunk == 0 &&
        start >= first_frontier - chunk && start <= last_frontier - chunk;
}

size_t lie_qwen_indexer_packed_scratch_bytes(uint32_t rows, uint32_t mask_words) {
    return rows == slice && mask_words == mask_pitch ?
        LIE_QWEN_INDEXER_PACKED_SCRATCH_BYTES : 0;
}

bool lie_qwen_indexer_packed_prefill_select(const lie_qwen_indexer_pair_request *request) {
    return lie_qwen_indexer_float_carry_select(request) &&
        supported_frontier(request->start) && request->first_token % slice == 0;
}

bool lie_qwen_indexer_packed_workspace(const lie_qwen_indexer_pair_binding *binding,
    uint32_t start, size_t score_storage_bytes, void **workspace) {
    const size_t native_bytes = (size_t)slice * pitch * sizeof(float);
    if (!workspace || !binding || !supported_frontier(start) ||
        binding->rows != slice || binding->max_blocks != pitch ||
        binding->mask_words != mask_pitch || binding->ratio != 4 ||
        binding->budget != 512 || binding->first_token >= chunk ||
        binding->first_token % slice || binding->score_bytes != native_bytes ||
        (uintptr_t)binding->scores % LIE_QWEN_INDEXER_PACKED_SCRATCH_ALIGNMENT ||
        score_storage_bytes < native_bytes + LIE_QWEN_INDEXER_PACKED_SCRATCH_BYTES)
        return false;
    lie_qwen_indexer_pair_binding complete = *binding;
    complete.score_bytes = native_bytes + LIE_QWEN_INDEXER_PACKED_SCRATCH_BYTES;
    lie_qwen_indexer_plan plan;
    if (!lie_qwen_indexer_float_carry_plan_make(&complete, &plan))
        return false;
    *workspace = (void *)((uintptr_t)binding->scores + native_bytes);
    return true;
}

bool lie_qwen_indexer_packed_chunk_workspace(const lie_qwen_indexer_pair_binding *binding,
    uint32_t start, size_t score_storage_bytes, void **workspace) {
    if (!binding || binding->rows != chunk || binding->first_token != 0 ||
        binding->query_bytes < (size_t)chunk * 4 * 128 * sizeof(float) ||
        binding->mask_bytes < (size_t)chunk * mask_pitch * sizeof(uint32_t))
        return false;
    // Validate the same score window as a single slice while retaining the
    // full query and mask spans in the alias check.
    lie_qwen_indexer_pair_binding first_slice = *binding;
    first_slice.rows = slice;
    return lie_qwen_indexer_packed_workspace(&first_slice, start, score_storage_bytes, workspace);
}
